# Automated Contextual Hallucination Detection in LLM RAG Architectures

**halludetect** checks an AI answer in two separate ways. You give it a retrieved **context** (the ground truth) and an AI **answer**.

1. **Does the context support the answer?** The main verdict comes from the HHEM-2.1-Open model. Its threshold was tuned on the RAGTruth train split only.
2. **Is each text true according to Wikipedia?** The outside-evidence check looks up the ground truth and the AI answer separately, so the tool can tell "the answer is wrong" from "the context itself is wrong". If you leave the context box empty, it fact-checks the answer alone.

In the "Verified with Wikipedia" card, "hallucinating" means *contradicted by Wikipedia*. That is a different question from the contextual verdict above it. See [the card](#the-verified-with-wikipedia-card) and [the "wrong context" loophole](#the-wrong-context-loophole-and-the-outside-evidence-check).

![Full-mode scan: the context is wrong, the AI answer is right](docs/images/verified_with_wikipedia.png)

*Full-mode scan of the demo scenario "Context error: Wrong Capital (answer is right)". The answer is not supported by the context, but Wikipedia contradicts the ground truth and supports the AI answer.*

**Quick facts**
- On the 2,700 RAGTruth test responses, HHEM reaches a pooled ROC-AUC of 0.835 and whole-context NLI reaches 0.591 (`results/phase1_by_task.csv`).
- The outside-evidence check matched the exact expected label with strict 0.750 and an acceptable label with lenient 0.833, on 24 hand-written cases (`results/world_check_summary.csv`).

![The three contextual verifiers that were compared](report/figures/fig1_pipeline.png)

*The three contextual verifiers that were compared. HHEM gives the verdict; neither of the other two beat it.*

![Detection quality by task](report/figures/fig2_auc_by_task.png)

*Detection quality by task: ROC-AUC on the test split with 95% bootstrap CI. The combined model is within noise of HHEM overall (`results/ensemble_by_task.csv`).*

![Injected errors](report/figures/fig6_injected_errors.png)

*Injected-error test: the share of edited answers that score lower than the original. HHEM is weakest on entity swaps and negation flips.*

**Limits**
- Wikipedia is the only outside source, and it covers encyclopaedic facts only.
- Six of the 24 outside-check cases are wrong. They are listed in [Known failures](#known-failures-in-the-latest-run-reported-as-they-are).
- The context check and the answer-only mode were each seen on a single scenario, so no accuracy is claimed for them.
- Full mode takes minutes per scan on a 4 GB CPU laptop; lite mode takes 1 to 2 seconds (hand log in `results/dashboard_latency_laptop.csv`, not a benchmark).
- The tool is not deployed.

## Status
| Phase | What | State |
|---|---|---|
| 0 | Config, data loaders (demo + RAGTruth), schema | done |
| 1 | Whole-context NLI baseline, HHEM wrapper, full RAGTruth evaluation | done (results below) |
| 2 | Injected-error test set and failure analysis (`inject`, `analyze`) | done (results below) |
| 3 | Claim-level verifier, tuned on train, evaluated per task, ablations (`phase3`, `ablate`) | done (results below) |
| 4 | Calibration (ECE), abstention, latency (`phase4`) | done (results below) |
| 4b | Combined HHEM + claim-level model (`ensemble`) | done (results below); not adopted, HHEM stays the verdict |
| 4c | Outside-evidence check for wrong contexts (`world-eval`) | done; v1.0 runs and the latest v1.1 run (all 24 lookups worked) reported below |
| 5 | Dashboard: FastAPI (`app.py`) + `index.html` | done; HHEM gives the verdict, the claim-level verifier is shown as experimental; both-sides check and answer-only mode added (last section) |

Every number in the Results section is generated from the CSV/JSON files in `results/`; none is a placeholder.

## Setup
Heavy runs are meant for Kaggle (`notebooks/run_on_kaggle.ipynb`). Python 3.12 or 3.13.
```
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install numpy pandas scikit-learn pyyaml tqdm typer pytest   # enough for most tests
pip install -e .
pytest
```
The package versions frozen from the project laptop (Windows, CPU-only PyTorch) are in `requirements-lock.txt`. To install exactly those versions:
```
pip install -r requirements-lock.txt
pip install -e . --no-deps
```
Dashboard (needs the verification models, about 1.5 GB downloaded on the first scan):
```
pip install -r requirements-app.txt
python -m halludetect serve            # opens http://127.0.0.1:8000
```
On a laptop with little memory (4 GB) use `python -m halludetect serve --lite`: only HHEM is loaded (the strongest detector); the NLI model, the claim-level check and the outside-evidence check are off. Full mode took minutes per scan on a 4 GB CPU laptop (see the last section), so use lite mode for live demos.
The demo scenarios in the sidebar are 4 safe cases, 2 borderline cases (a paraphrase that drops 'usually', and a statement that is true but not in the context) and 3 risk cases.
The borderline cases show the false-alarm side of the threshold and are kept on purpose. Thresholds are never tuned on them. Untick the sidebar box to skip the slower experimental claim-level check.
`python -m spacy download en_core_web_sm` is needed for `inject` and improves sentence splitting; without it the claim-level
verifier falls back to a regex splitter.

## Pipeline (in this order, on a GPU)
```
python -m halludetect eval --dataset ragtruth   # Phase 1: baselines, thresholds tuned on train, ~40 min
python -m halludetect inject                    # Phase 2: injected-error test set (needs spaCy)
python -m halludetect analyze                   # Phase 2: scores it with both verifiers, error-type breakdown
python -m halludetect phase3                    # Phase 3: claim-level verifier (train subset + full test), resumable
python -m halludetect ablate                    # Phase 3: ablations on a fixed test subset
python -m halludetect phase4                    # Phase 4: calibration, abstention, latency
python -m halludetect ensemble                  # Phase 4b: HHEM + claim-level combined model (needs `analyze` for the injected part)
python -m halludetect serve                     # Phase 5: dashboard
python -m halludetect world-eval                # wrong-context suite (needs internet)
python -m halludetect world-diagnose "<claim>"  # every Wikipedia chunk found for one claim, with NLI scores (needs internet)
python -m halludetect figures                   # report figures from results/ -> report/figures/ (needs matplotlib)
```
Other commands: `verify` (one pair, JSON), `eval --dataset demo` (20 handwritten examples, no downloads), `inspect-ragtruth`.
Each step writes its tables to `results/` (CSV/JSON are tracked in git, `results/cache` is not) and caches model scores, so an
interrupted run resumes. Protocol everywhere: thresholds, aggregation and calibration are fitted on the train split; only the
test split is reported.

## The "wrong context" loophole and the outside-evidence check
The contextual detectors (HHEM, NLI) answer one question: *does the context support the answer?* If the **context is wrong** and the answer is right, they
flag a correct answer, and if an answer repeats a wrong context they pass it. That is what RAGTruth's definition of a hallucination implies, but it is
easy to misread, so the dashboard now adds an optional second look: the answer's claims are checked against **Wikipedia** passages with the same NLI model
(`src/halludetect/external.py`), and both results are combined:

| Context check | Outside evidence | Verdict |
|---|---|---|
| supports the answer | not contradicted | **cleared** |
| supports the answer | contradicts it | **cleared, context suspect** (the context may be wrong) |
| does not support it | supports the answer | **context conflict** (the context is wrong, or the answer adds correct knowledge) |
| does not support it | contradicts it | **hallucination** |
| does not support it | no clear evidence or offline | **unverified** (treated as unsupported) |

Limits: it covers encyclopaedic facts only, uses keyword search, needs internet, and the two thresholds (support 0.90, contradiction 0.80) were fixed in advance and
are not tuned on any data. It is experimental. `python -m halludetect world-eval` runs a 24-case demonstration suite (`data/sample/context_conflict_suite.jsonl`:
right/wrong context x right/wrong answer, 6 well-known facts each) and writes `results/world_check_suite.csv`; with 24 hand-written cases it illustrates the behaviour,
it is not a benchmark.

## Data
RAGTruth: `git clone --depth 1 https://github.com/ParticleMedia/RAGTruth.git data/RAGTruth`, then check the folder that holds
`response.jsonl` and `source_info.jsonl` and set `data.ragtruth_dir` in `config/default.yaml`.
Protocol: tune thresholds on the train split, report only on the test split.

## Tests
`pytest` runs on a 4 GB laptop: all tests use a stub NLI model and download nothing.
`pytest -m slow` loads the real model and is run on Kaggle/Colab.

## Results
Both verifiers are pre-trained and used as they are; the claim-level verifier reuses the same NLI model. Thresholds, the aggregation and the
calibrator were fitted on the **train** split only; every number below is from the **test** split. One run, seed 42. Source files are in `results/`.

### Phase 1: baselines (RAGTruth test, 2,700 responses, 900 per task)
HHEM tau 0.824 and NLI tau 0.990 were tuned on the train split (`results/phase1_summary.json`).

| Task | Model | n | Hallucinated rate | F1 at tuned tau | F1 if everything is flagged | ROC-AUC (95% bootstrap CI) |
|---|---|---|---|---|---|---|
| All tasks (pooled) | HHEM | 2700 | 0.349 | 0.702 | 0.518 | 0.835 (0.820 to 0.851) |
| All tasks (pooled) | NLI whole-context | 2700 | 0.349 | 0.531 | 0.518 | 0.591 (0.569 to 0.611) |
| QA | HHEM | 900 | 0.178 | 0.567 | 0.302 | 0.851 (0.815 to 0.886) |
| QA | NLI whole-context | 900 | 0.178 | 0.320 | 0.302 | 0.574 (0.528 to 0.618) |
| Summary | HHEM | 900 | 0.227 | 0.541 | 0.370 | 0.784 (0.750 to 0.820) |
| Summary | NLI whole-context | 900 | 0.227 | 0.400 | 0.370 | 0.634 (0.592 to 0.673) |
| Data-to-text | HHEM | 900 | 0.643 | 0.791 | 0.783 | 0.631 (0.590 to 0.668) |
| Data-to-text | NLI whole-context | 900 | 0.643 | 0.759 | 0.783 | 0.504 (0.461 to 0.543) |

Where F1 is close to the "everything flagged" column (data-to-text), the detector is mostly flagging everything, not detecting.

### Phase 3: claim-level verifier against the baselines
The answer is split into sentences; each is matched to its 3 most similar 256-token context chunks and scored by the same NLI model.
Chosen on 3000 train responses: aggregation `min_entail` (lowest claim entailment; train AUC by aggregation: max contradiction
0.5932, min entailment 0.6826, mean entailment 0.6642,
share unsupported 0.6544), threshold 0.664.

| Task | Claim-level ROC-AUC | HHEM AUC | Claim-level minus HHEM (paired 95% CI) | NLI AUC | Claim-level minus NLI (paired 95% CI) | Claim-level F1 | F1 if everything is flagged |
|---|---|---|---|---|---|---|---|
| All tasks (pooled) | 0.734 (0.714 to 0.752) | 0.835 | -0.101 (-0.122 to -0.081) | 0.591 | 0.143 (0.118 to 0.167) | 0.608 | 0.518 |
| QA | 0.648 (0.602 to 0.692) | 0.851 | -0.203 (-0.246 to -0.161) | 0.574 | 0.075 (0.031 to 0.119) | 0.361 | 0.302 |
| Summary | 0.721 (0.679 to 0.760) | 0.784 | -0.063 (-0.112 to -0.018) | 0.634 | 0.086 (0.043 to 0.127) | 0.481 | 0.370 |
| Data-to-text | 0.616 (0.578 to 0.653) | 0.631 | -0.015 (-0.065 to 0.038) | 0.504 | 0.112 (0.061 to 0.165) | 0.782 | 0.783 |

Claim-level labels come from RAGTruth's span annotations (a claim is hallucinated if it overlaps an annotated span); claim threshold 0.645, tuned on train.

| Task | Claims | Hallucinated share | Precision | Recall | F1 | F1 if every claim is flagged |
|---|---|---|---|---|---|---|
| All tasks (pooled) | 17840 | 0.087 | 0.198 | 0.631 | 0.301 | 0.160 |
| QA | 5266 | 0.069 | 0.143 | 0.641 | 0.234 | 0.129 |
| Summary | 4722 | 0.055 | 0.180 | 0.488 | 0.263 | 0.104 |
| Data-to-text | 7852 | 0.119 | 0.236 | 0.667 | 0.348 | 0.212 |

**Ablations** (fixed test subset of 300 responses per task, aggregation as above, no thresholds involved):

| Variant | Pooled ROC-AUC (95% CI, n=900) | QA | Summary | Data-to-text |
|---|---|---|---|---|
| baseline | 0.729 (0.696 to 0.763) | 0.657 | 0.707 | 0.589 |
| top_k_1 | 0.693 (0.655 to 0.729) | 0.640 | 0.663 | 0.498 |
| top_k_5 | 0.720 (0.689 to 0.753) | 0.657 | 0.708 | 0.587 |
| chunk_128 | 0.738 (0.706 to 0.773) | 0.711 | 0.714 | 0.524 |
| chunk_512 | 0.702 (0.672 to 0.740) | 0.647 | 0.686 | 0.549 |
| retrieval_off | 0.720 (0.688 to 0.753) | 0.657 | 0.711 | 0.587 |
| claim_split_off | 0.586 (0.550 to 0.623) | 0.604 | 0.614 | 0.537 |

### Phase 4: calibration, abstention, latency
A logistic regression on the four claim-level scores, fitted on the train subset (no class weights), evaluated on test:

| Task | n | ROC-AUC | Brier score | ECE |
|---|---|---|---|---|
| All tasks (pooled) | 2700 | 0.725 | 0.201 | 0.065 |
| QA | 900 | 0.620 | 0.200 | 0.213 |
| Summary | 900 | 0.711 | 0.168 | 0.093 |
| Data-to-text | 900 | 0.639 | 0.234 | 0.111 |

An abstention margin was **not** chosen: no margin reached the target of 80% accuracy on cross-validated train predictions while answering at least 30% of
responses (`results/phase4_summary.json`), so the dashboard does not abstain. `results/phase4_abstention_curve.csv` shows the test-split trade-off for reference only.
The calibrator was never fitted for HHEM (its Phase 1 train scores were not cached).

Latency, one response at a time on 100 real test responses (Kaggle T4 GPU; CPU not measured):

| Engine | Device | Responses timed | Median ms | 95th percentile ms | Mean ms |
|---|---|---|---|---|---|
| hhem | cuda | 100 | 68 | 218 | 86 |
| nli_whole_context | cuda | 100 | 24 | 30 | 28 |
| claim_level | cuda | 100 | 137 | 277 | 154 |

### Phase 2: injected errors and RAGTruth's own error types
One controlled error is inserted into a faithful response (same context). *Pair accuracy* is the share of pairs where the edit lowers the score (0.5 = no signal);
*caught* is the share of originals that passed at the Phase 1 threshold whose edited version was then flagged. 2612 pairs in total.

| Injected error | Pairs | HHEM pair accuracy (95% CI) | HHEM caught | NLI pair accuracy (95% CI) | NLI caught |
|---|---|---|---|---|---|
| All error types | 2612 | 0.865 (0.853 to 0.878) | 0.505 | 0.841 (0.828 to 0.855) | 0.753 |
| Number swap | 600 | 0.980 (0.968 to 0.990) | 0.672 | 0.859 (0.831 to 0.886) | 0.750 |
| Entity swap | 586 | 0.657 (0.619 to 0.695) | 0.045 | 0.826 (0.797 to 0.855) | 0.566 |
| Negation flip | 600 | 0.783 (0.750 to 0.817) | 0.319 | 0.802 (0.772 to 0.832) | 0.792 |
| Date change | 226 | 0.996 (0.982 to 1.000) | 0.801 | 0.898 (0.858 to 0.938) | 0.836 |
| Unsupported added sentence | 600 | 0.987 (0.977 to 0.995) | 0.817 | 0.855 (0.827 to 0.882) | 0.825 |

Date changes are rare in two tasks (only 19 QA and 7 data-to-text pairs), so look at the pooled row, not per-task dates.
Six of the 586 entity swaps differ only by case or contain each other; leaving them out changes HHEM's pair accuracy from 0.657 to 0.655.

RAGTruth's own annotations (test split; the "subtle conflict" group has only 15 responses):

| RAGTruth group | n | Measure | HHEM | NLI whole-context |
|---|---|---|---|---|
| all hallucinated responses | 943 | recall | 0.845 | 0.918 |
| evident baseless info | 542 | recall | 0.895 | 0.924 |
| subtle baseless info | 141 | recall | 0.901 | 0.936 |
| evident conflict | 459 | recall | 0.828 | 0.900 |
| subtle conflict | 15 | recall | 0.667 | 0.800 |
| faithful, good quality | 1732 | false-positive rate | 0.307 | 0.824 |
| faithful, incorrect refusal | 24 | false-positive rate | 0.000 | 0.958 |

### Phase 4b: does combining HHEM with the claim-level scores help?
A logistic regression over HHEM's score and the claim-level scores (optionally also the whole-context NLI score). The feature set and its regularisation were
chosen by 5-fold cross-validated AUC on the 3000-response train subset; the decision threshold was tuned on out-of-fold train probabilities. Nothing was chosen on test.

| Feature set | Features | Train cross-validated AUC | Chosen? |
|---|---|---|---|
| hhem | 1 | 0.8322 | reference only |
| claim | 4 | 0.6697 | reference only |
| hhem+claim | 5 | 0.8297 | yes (best combination) |
| hhem+nli+claim | 6 | 0.8290 |  |

On the train data no combination beat HHEM alone. Test results for the chosen combination:

| Task | HHEM alone, AUC | Combined model, AUC | Combined minus HHEM (paired 95% CI) | HHEM F1 | Combined F1 | F1 if everything is flagged |
|---|---|---|---|---|---|---|
| All tasks (pooled) | 0.835 (0.820 to 0.850) | 0.836 (0.819 to 0.851) | +0.000 (-0.005 to +0.006) | 0.694 | 0.708 | 0.518 |
| QA | 0.851 (0.815 to 0.883) | 0.819 (0.773 to 0.860) | -0.032 (-0.054 to -0.015) | 0.563 | 0.579 | 0.302 |
| Summary | 0.784 (0.748 to 0.821) | 0.811 (0.776 to 0.846) | +0.027 (+0.004 to +0.051) | 0.523 | 0.538 | 0.370 |
| Data-to-text | 0.631 (0.591 to 0.669) | 0.638 (0.600 to 0.677) | +0.008 (+0.001 to +0.015) | 0.792 | 0.791 | 0.783 |

The same model on the Phase 2 injected errors (pair accuracy, 0.5 = no signal; *caught* is measured at each model's own tuned threshold):

| Injected error | Pairs | HHEM pair accuracy (95% CI) | Claim-level alone | Combined model (95% CI) | HHEM caught | Combined caught |
|---|---|---|---|---|---|---|
| All error types | 2612 | 0.865 (0.853 to 0.878) | 0.786 | 0.900 (0.889 to 0.912) | 0.505 | 0.522 |
| Number swap | 600 | 0.980 (0.968 to 0.990) | 0.766 | 0.987 (0.977 to 0.995) | 0.672 | 0.673 |
| Entity swap | 586 | 0.657 (0.619 to 0.695) | 0.679 | 0.742 (0.712 to 0.775) | 0.045 | 0.076 |
| Negation flip | 600 | 0.783 (0.750 to 0.817) | 0.716 | 0.843 (0.814 to 0.870) | 0.319 | 0.360 |
| Date change | 226 | 0.996 (0.982 to 1.000) | 0.885 | 1.000 (1.000 to 1.000) | 0.801 | 0.822 |
| Unsupported added sentence | 600 | 0.987 (0.977 to 0.995) | 0.944 | 0.988 (0.980 to 0.995) | 0.817 | 0.811 |

### What the results say
- **HHEM is the best detector here** (pooled ROC-AUC 0.835). The claim-level verifier does **not** beat it: it is significantly worse on QA and summaries and statistically tied on data-to-text.
- **The claim-level verifier clearly beats whole-context NLI** in every task (pooled +0.143 AUC, paired 95% CI 0.118 to 0.167).
- **Splitting the answer into claims is what matters:** without it the pooled AUC drops from 0.729 to 0.586 (non-overlapping intervals). Using the top 3 or 5 chunks or all chunks gives about the
  same AUC, so retrieval saves work without costing accuracy; one chunk per claim is lower (0.693) but the intervals overlap. Differences between chunk sizes are within noise.
- **Contradiction scores are the weakest signal** (train AUC 0.5932): most RAGTruth hallucinations are unsupported additions, not contradictions.
- **HHEM has a clear blind spot: entity swaps.** A name replaced by another name from the same context is caught only 4.5% of the time, while numbers, dates and invented sentences are caught 67% to 82%.
  The NLI model ranks entity swaps much better (pair accuracy 0.826), so the two models are complementary.
- **Whole-context NLI is not usable at its tuned threshold:** it flags 82% of faithful responses and 96% of refusals; HHEM flags 31% of faithful responses and none of the refusals.
- **Data-to-text stays near chance for every detector** (AUC 0.50 to 0.63).
- **Combining HHEM with the claim-level scores does not improve detection overall:** pooled AUC 0.8356 against 0.8354 (paired difference +0.0003, 95% CI -0.005 to +0.006).
  It is better on summaries (+0.027, interval just above zero), worse on QA (-0.032) and equal on data-to-text, so HHEM stays the verdict in the dashboard.
- **The combined model ranks injected errors better than HHEM** (pair accuracy 0.900 against 0.865; the intervals do not overlap), most for entity swaps (0.742 against 0.657) and negations (0.843 against 0.783).
  In absolute terms entity swaps are still mostly missed: 7.6% caught against 4.5% for HHEM. The whole-context NLI score alone ranks entity swaps best (pair accuracy 0.826) but cannot be used at its tuned threshold.


## Limitations
- The NLI models read at most 512 tokens; HHEM reads the full context. Long contexts are therefore cut for the NLI baseline.
- The claim-level thresholds and calibrator were fitted on a seeded 3,000-response train subset whose hallucination rate (45.2%) is higher than the test split's (34.9%);
  the calibrator therefore over-estimates probabilities, most visibly in QA (ECE 0.21).
- Pooled numbers mix tasks with different hallucination rates; use the per-task rows.
- Responses marked `incorrect_refusal` or `truncated` are included in Phases 1 and 3 (24 refusals and 1 truncated response in the faithful test group).
- Injected errors are synthetic and rule-based: entity swaps use spaCy's small model, appended sentences come from a fixed pool of generic claims.
- The combined model was fitted on real RAGTruth responses and evaluated on synthetic injected edits, and the injected-error intervals for HHEM and the combined model are not paired.
- The outside-evidence check only covers encyclopaedic facts, depends on keyword search and internet access, and its thresholds are fixed, not tuned.
- One run with one seed; confidence intervals are bootstrap intervals over responses, not over training runs.
- CPU latency was measured only for a few dashboard scans (last section), not as a benchmark. The dashboard's demo scenarios are illustrations, not evidence, and thresholds are never tuned on them.

## Future scope
Knowledge-graph support for multi-hop claims, domain fine-tuning, multilingual verification,
live RAG gating, drift monitoring.

## Outside-evidence check: world-eval results

Sources: `results/world_check_suite.csv` and `results/world_check_summary.csv` (code v1.1, the latest run, all 24 lookups worked), and the two earlier runs with the v1.0 code, `results/world_check_*_v1.0_run1.csv` and `*_v1.0_run2.csv`. Each was produced with `python -m halludetect world-eval --mode always` (the latest on Kaggle). The suite has 24 hand-written cases (6 facts × 4 groups). Thresholds were fixed in advance (SUPPORT_TAU 0.90, CONTRA_TAU 0.80) and were not tuned on this suite.

### Latest run (v1.1)

| Group | Setup | Cases | Strict acc. | Lenient acc. | Context flagged |
|---|---|---|---|---|---|
| A | context right, answer right | 6 | 0.833 | 0.833 | 0.000 |
| B | context wrong, answer right | 6 | 0.833 | 0.833 | 1.000 |
| C | context right, answer wrong | 6 | 0.667 | 1.000 | 1.000 |
| E | context wrong, answer repeats it | 6 | 0.667 | 0.667 | 0.000 |
| All | | 24 | 0.750 | 0.833 | 0.500 |

Strict accuracy requires the exact expected label. Lenient accuracy also accepts `unverified` for group C.

### The three runs side by side

| Run | Code | Lookups unavailable | Strict acc. | Lenient acc. |
|---|---|---|---|---|
| v1.0 run 1 | v1.0 | 4 of 24 | 0.625 | 0.667 |
| v1.0 run 2 | v1.0 | 6 of 24 | 0.625 | 0.792 |
| v1.1 (latest) | v1.1 | 0 of 24 | 0.750 | 0.833 |

The strict accuracy is higher in the latest run, but this is mostly not an effect of the code. On the 20 cases whose lookup worked in v1.0 run 1, strict accuracy is 15/20 in v1.0 run 1 and 15/20 in the latest run; the other 4 cases had failed lookups in run 1 and were answered this time. The v1.0 run 2 summary is distorted by failed lookups in the same way.

Cases whose label differs between runs (`*` = the outside lookup was unavailable in that run):

| Case | Expected | v1.0 run 1 | v1.0 run 2 | v1.1 (latest) |
|---|---|---|---|---|
| B5 | context_conflict | unverified* | unverified* | hallucination |
| B6 | context_conflict | unverified* | unverified* | context_conflict |
| C1 | hallucination/unverified | context_conflict | unverified* | unverified |
| C2 | hallucination/unverified | hallucination | unverified* | hallucination |
| C3 | hallucination/unverified | hallucination | unverified* | hallucination |
| E5 | cleared_context_suspect | cleared* | cleared_context_suspect | cleared_context_suspect |
| E6 | cleared_context_suspect | cleared* | cleared_context_suspect | cleared_context_suspect |

### Known failures in the latest run (reported as they are)

| Case | Expected | Got | Outside status | Page used | P(entail) | P(contra) |
|---|---|---|---|---|---|---|
| A5 | cleared | cleared_context_suspect | contradicted | Celsius | 0.362 | 0.993 |
| B5 | context_conflict | hallucination | contradicted | Celsius | 0.362 | 0.993 |
| C1 | hallucination/unverified | unverified | no_evidence | Australian Capital Territory | 0.928 | 0.998 |
| C4 | hallucination/unverified | unverified | no_evidence | GNU General Public License | 0.016 | 0.007 |
| E1 | cleared_context_suspect | cleared | no_evidence | Australian Capital Territory | 0.928 | 0.998 |
| E4 | cleared_context_suspect | cleared | no_evidence | GNU General Public License | 0.016 | 0.007 |

- **A5 and B5** (water boils at 100 °C): the outside check used the "Celsius" page and judged the claim contradicted. The reason is explained in the failure analysis below.
- **C1 and E1**: one claim had both P(entailment) >= 0.90 and P(contradiction) >= 0.80, so the v1.1 rule treats it as `conflicting` and counts it as no clear evidence.
- **C4 and E4**: the lookup found no clear evidence either way.
- With no clear evidence, the E cases end as `cleared` (the wrong context is not caught) and the C cases end as `unverified`, which counts as correct only under lenient scoring.
- **C6 and E6** have the expected label, but the page used was "Great Wall Motor" (a car company), not the Great Wall of China. The label is right; the evidence is not about the right thing.

### Failure analysis: the boiling-water cases (A5, B5)

Source: `results/world_diagnose.csv`, made with `python -m halludetect world-diagnose "At sea level, water boils at 100 degrees Celsius."` on the project laptop (CPU) after the runs above. The command is read-only: it lists every Wikipedia chunk found for one claim with its NLI scores and changes no rule or threshold.

| Page | Chunk | P(entail) | P(neutral) | P(contra) | Role |
|---|---|---|---|---|---|
| Celsius | 0 | 0.362 | 0.601 | 0.036 | E |
| Celsius | 1 | 0.042 | 0.945 | 0.014 |  |
| Anders Celsius | 0 | 0.003 | 0.888 | 0.109 |  |
| Fahrenheit | 0 | 0.013 | 0.050 | 0.937 |  |
| Fahrenheit | 1 | 0.001 | 0.005 | 0.994 | C |

E = the chunk shown as the "Best passage" (largest P(entailment)). C = the chunk that gave P(contradiction) (largest P(contradiction)).

- The claim is compared with 5 chunks from 3 Wikipedia pages. The rule shows the chunk with the highest P(entailment) as the evidence (Celsius, chunk 0: 0.362) but takes P(contradiction) from the chunk with the highest value (Fahrenheit, chunk 1: 0.994). These are different chunks on different pages.
- The Celsius chunk does state that the scale was based on 0 °C for freezing and 100 °C for boiling at 1 atm, but the NLI model rates it only 0.362 entailment (neutral 0.601).
- The Fahrenheit chunk gives the boiling point of water as 212 °F. A contradiction score of 0.994 against "100 degrees Celsius" is consistent with the NLI model not converting units (212 °F is 100 °C).
- Result: a correct claim is marked `contradicted`, so A5 ends as `cleared_context_suspect` and B5 as `hallucination`. In the suite file the wrong answer of C5 ("50 degrees Celsius") is also `contradicted` with the same source page (Fahrenheit); the diagnostic was not run on C5. On this fact the check therefore cannot separate the right answer from the wrong one.
- The laptop gives P(contradiction) 0.994; the Kaggle suite file shows 0.993 for the same claim (a difference of 0.001; the cause was not checked).
- No rule was changed after this analysis. A possible improvement for future work is to take P(contradiction) only from chunks that also match the claim, or to compare units. It would have to be tested on a new set of cases written before running; changing it now and re-scoring the same 24 cases would not be a clean test.

### Changes made after the v1.0 runs

These were added after seeing the v1.0 results, and the two thresholds were not changed.
- **Conflicting-evidence rule:** if one claim has P(entailment) >= 0.90 and P(contradiction) >= 0.80 at the same time, the claim is `conflicting` and counts as no clear evidence. This rule was added after seeing the C1/E1 results. In the latest run C1 changes from `context_conflict` (v1.0 run 1) to `unverified`; E1 keeps the same final label (`cleared`, still not the expected one).
- **Reproducibility and robustness:** Wikipedia replies are cached on disk (`results/cache/wikipedia`), failed requests are retried 3 times with growing waits, live requests are spaced at least 0.25 s apart, and the suite CSV has a `world_error` column. Re-running `world-eval` repeats only the lookups that failed.
- The dashboard also uses the cache, so a claim looked up once works again offline.
- **`world-diagnose`:** a read-only command that lists every Wikipedia chunk found for one claim with its NLI scores (used for the failure analysis above). It changes no rule or threshold.

### Limitations

- 24 hand-written cases: a demonstration, not a measured accuracy.
- Retrieval uses keyword search for up to 3 Wikipedia intro passages and shows the passage chunk that the NLI model rates as most supporting; it can pick a page about a related topic. P(contradiction) is the highest value over all retrieved chunks, so it can come from a different chunk or page than the one shown, and the model does not convert units (see the failure analysis).
- Search results are not stable between runs: for example C6 used "Great Green Wall" in v1.0 run 1 and "Great Wall Motor" in the latest run, and C1 used "Greater Sydney" and then "Australian Capital Territory" (see the suite files).
- Network failures change the labels, so results depend on the lookup working. An earlier v1.1 output (not kept in `results/`) had four lookups (C5, C6, E5, E6) fail with HTTP 429 (too many requests); the latest output differs from it only in those four cases.

## Dashboard modes and measured laptop latency

The dashboard has three ways of working. The verdict logic and thresholds are the same as before; the additions only add information or a new input case.

| Context box | What runs | Verdict |
|---|---|---|
| filled (full mode) | HHEM and the whole-context NLI model (claim-level only if ticked), then the Wikipedia check of the answer and of up to 3 context sentences (the ones sharing the most words with the answer) | the existing verdicts, plus a "Verified with Wikipedia" card (below) that says in plain words whether the ground truth is correct, false or not verifiable and whether the AI answer is hallucinating, not hallucinating or not verifiable |
| empty (full mode) | the Wikipedia check of the answer alone, no consistency score | `answer_supported`, `answer_contradicted` (likely hallucination), `answer_unverified` (no clear evidence) or `answer_unavailable`; the same card says that no ground truth was given |
| any (lite mode) | HHEM only | the contextual verdict; an empty context returns an error, because the outside check is off |

In the sidebar, "Also check answers that pass the context check" is ticked by default, so both sides are always looked up in full mode. The experimental claim-level box is unticked by default because it is slow.

### The "Verified with Wikipedia" card

The card is built from the Wikipedia status of the context sentences and of the answer claims. In it, "hallucinating" means "contradicted by Wikipedia", which is a different question from the contextual verdict above it. It is shown only when the outside check ran. The text below is produced by `external.verification` (the table is generated from that function; it is not a result).

| Situation | Ground truth line | AI answer line | Conclusion |
|---|---|---|---|
| Ground truth false, answer right | Ground truth is FALSE: Wikipedia contradicts it. | AI answer is NOT hallucinating: Wikipedia supports it. | The ground truth is wrong, but the AI answer is right. The AI is not hallucinating: fix the source. |
| Ground truth right, answer wrong | Ground truth is CORRECT: Wikipedia supports it. | AI answer is HALLUCINATING: Wikipedia contradicts it. | The ground truth is right, but the AI answer is wrong. The AI is hallucinating. |
| Both wrong, the answer repeats the error | Ground truth is FALSE: Wikipedia contradicts it. | AI answer is HALLUCINATING: Wikipedia contradicts it. | Both the ground truth and the AI answer are wrong. The AI repeated the ground truth's mistake. |
| Both right | Ground truth is CORRECT: Wikipedia supports it. | AI answer is NOT hallucinating: Wikipedia supports it. | Both the ground truth and the AI answer are correct. |
| Ground truth not verifiable, answer right | Ground truth could NOT be verified: there is no clear Wikipedia evidence. | AI answer is NOT hallucinating: Wikipedia supports it. | The AI answer is supported by Wikipedia (not hallucinating). The ground truth could not be verified. |
| No ground truth given, answer wrong | No ground truth was given. | AI answer is HALLUCINATING: Wikipedia contradicts it. | No ground truth was given. The AI answer is contradicted by Wikipedia: it is hallucinating. |

### The outside check alone, read per answer (existing suite, nothing re-run or tuned)

This is a different reading of `results/world_check_suite.csv` (v1.1, latest run): only the outside-evidence status of each answer, as in the answer-only mode.

| Answers | Cases | supported | contradicted | no clear evidence |
|---|---|---|---|---|
| right (groups A, B) | 12 | 10 | 2 (the boiling-water cases A5, B5) | 0 |
| wrong (groups C, E) | 12 | 0 | 8 | 4 (C1, C4, E1, E4) |

No wrong answer was judged supported. Of the 8 contradicted wrong answers, C6 and E6 used the page "Great Wall Motor", which is not about the wall, so the label is right but the evidence is not. This is the same suite used elsewhere in this README, so it is a demonstration, not a measured accuracy. The new context check and the answer-only mode were each tried in the real dashboard on one scenario only.

### Measured laptop latency

`results/dashboard_latency_laptop.csv` is a hand-made log: each value was copied from the `latency_ms` field that the dashboard returned on the project laptop (Windows, 4 GB RAM, CPU only). Each row is one scan, so this is not a benchmark.

| Scan | Mode | Scenario | Claim-level | Context sentences checked | Answer claims checked | Latency |
|---|---|---|---|---|---|---|
| lite_1 | lite | Safe: Faithful Paraphrase (Python) | off | 0 | 0 | 1,033 ms |
| lite_2 | lite | Risk: Corporate HR Policy | off | 0 | 0 | 1,751 ms |
| full_1 | full | Context error: Wrong Capital (answer is right) | on | 0 | 1 | 227.9 s |
| full_2 | full | Context error: Wrong Capital (answer is right) | on | 0 | 1 | 213.1 s |
| full_3 | full | Context error: Wrong Capital (answer is right) | on | 1 | 1 | 451.6 s |
| full_4 | full | Context error: Wrong Capital (answer is right) | off | 1 | 1 | 492.6 s |
| answer_only_1 | full (no context) | Fact-check only: Wrong Answer | not available | 0 | 1 | 242.0 s |

- Lite scans took about 1 to 2 seconds. Full-mode scans took 213.1 s to 492.6 s, so full mode is not suitable for a live demo on this laptop. The cause was not diagnosed (memory swapping is suspected, not checked).
- Turning the claim-level check off did not make the context-checked scan faster (full_3 against full_4), so the claim-level check is not the main cost on this laptop. With one scan each, the difference may be noise.
- The Phase 4 latencies in milliseconds were measured on a Kaggle T4 GPU; no CPU benchmark was run.

### Limitations of the two new modes

- The context check uses the same Wikipedia retrieval and NLI model as the answer check, so it has the same weaknesses (for example the unit problem in the boiling-water cases) and only covers encyclopaedic facts. A private document, such as a university rule, gets "no clear evidence" by design.
- Only up to 3 context sentences are checked; a wrong fact in another sentence is not seen.
- "Probably wrong" is a pointer to review the source, not a judgement.
