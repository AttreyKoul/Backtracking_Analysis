# Is It the Revision or the Word? Separating Revision Signals from Marker Words in Reasoning Traces

Code for the probe experiments in the paper Is It the Revision or the Word? Separating Revision Signals from Marker Words in Reasoning Traces.

**Setup:**
- Four R1-distilled models solve 300 MATH problems: DeepSeek-R1-Distill-Llama-8B, -Qwen-1.5B, -Qwen-7B and -Qwen-14B. Llama-3.1-8B-Instruct is a non-reasoning control.
- **The question:** do the models' residual activations distinguish genuine self-revisions from the same marker words ("wait", "actually", "alternatively", …) used as filler, beyond the marker word itself?
- **The test:** a linear probe on matched marker events, plus robustness, timing, transfer, geometry and work-remaining analyses.

**Compute:** everything runs in Google Colab. GPU stages for the original traces and activations ran on one A100 80 GB. Later runs record their GPU, package versions and wall-clock time in a run manifest. Nothing requires more than an A100 80GB GPU


## Layout

```
pipeline/     data generation, labelling, activation extraction and the probe, in run order
analyses/     probe robustness, surface form / position, timing, transfer, geometry, work remaining;
              Llama-8B window diagnostic
smoke_test/   runs every notebook and script end to end on synthetic data (no GPU, no API, no Drive)
```

## Data folder

All notebooks and scripts read and write one folder, `DATA_ROOT`, set near the top of each file.
- The default is `/content/gdrive/MyDrive/llm_planning_study` (Google Drive in Colab).
- To use another folder, change that line or set the environment variable `REVISION_DATA_ROOT`.

```
DATA_ROOT/
  dataset_summary.json                    the 300 sampled problems (01)
  traces/{model}/{problem_id}.json        one greedy trace per problem (01)
  labels/{model}/{problem_id}.json        verified revisions (02)
  activations/{model}/                    revision windows (03)
  rejects/{model}_*.json                  rejected candidates and confirmed fillers (04)
  activations_filler/{model}/             filler windows (05)
  activations_reextract_2026_11/          re-extracted Llama-8B revision windows (11)
  activations_filler_reextract_2026_11/   re-extracted Llama-8B filler windows (11)
  results_v3/                             probe table (06; *_llama8b_reextract.json from 11)
  arr_datasets/                           new-dataset pilots and runs (12)
  hand_labeling_export/                   probe analyses (probe_robustness_checks*.json,
                                          probe_surface_position/{model}.json), GPT-4o validation
                                          workbook and results, run logs and manifests
```


## Run order

| # | File | Compute | Writes | Used for |
|---|---|---|---|---|
| 01 | `pipeline/01_generate_traces.ipynb` | GPU, per model | `traces/`, `dataset_summary.json` | everything |
| 02 | `pipeline/02_detect_and_verify_revisions.ipynb` | OpenAI API, per model | `labels/` | revision counts and attrition; all revision events |
| 03 | `pipeline/03_extract_revision_activations.ipynb` | GPU, per model | `activations/` | probe (Qwen models; Llama-8B comes from 11) |
| 04 | `pipeline/04_recover_and_confirm_fillers.ipynb` | CPU + OpenAI API | `rejects/` | filler counts; filler events |
| 05 | `pipeline/05_extract_filler_activations.ipynb` | GPU, per model | `activations_filler/` | probe |
| 06 | `pipeline/06_matched_marker_probe.ipynb` | CPU, hours | `results_v3/task1_residual_*.json` | **probe table at the stored window centre** (Part A: layer, CIs; Part B: residual), Qwen models |
| 10 | `pipeline/10_validate_gpt4o_labels.ipynb` | CPU + one annotator's labelling pass | validation workbook and results | GPT-4o precision and recall |
| 11 | `pipeline/11_reextract_llama8b.py` | GPU (`revision`, `filler`), then CPU (`verify`, `probe`) | `activations_reextract_2026_11/`, `activations_filler_reextract_2026_11/`, `results_v3/*_llama8b_reextract.json` | **Llama-8B probe row** (see caveats) |
| — | `analyses/probe_robustness_checks.py` | CPU, hours (the first pass reads every activation file) | `probe_robustness_checks*.json`, `probe_robustness_draws*.json` | PCA size, held-out layer choice, repetition control, positions −5…+3 (`ACTIVATIONS = "llama8b_reextract"` for Llama-8B) |
| — | `analyses/probe_surface_and_position.py` | CPU, hours per model (one Colab runtime per model can run side by side) | `probe_surface_position/{model}.json` | surface form; probe matched on surface form; sentence-initial markers; **probe table at the marker's first token (position 0) and the token before it (−1)**; held-out layer check; repetition control at 0 (`rep0`); tables without mid-word markers (`nomidword`); exploratory parts `lead`, `transfer`, `geometry`, `state` |
| — | `analyses/diagnose_llama8b_window_alignment.py` | CPU, tokenizers only | `llama8b_window_alignment.json` | why the original Llama-8B window positions could not be reproduced |
| 12 | `pipeline/12_new_datasets.py` | GPU + OpenAI API (`pilot`, `full`), CPU (`probe_rest`) | `arr_datasets/` | new-dataset pilots, drop rule, and (for kept datasets) the probe replication |

`.py` files are scripts: paste one into a Colab cell, or run it with `%run`. Each sets its stages or parts near the top and resumes where it stopped.

**One-cell runners.** Each embeds the scripts verbatim and sets only their settings lines; the smoke test fails if an embedded copy differs from the file. Both resume after a restart and have `MODE = "results"`, which prints what has finished without loading a model.
- `pipeline/RUN_probe_main.py`:
  - step `datasets`: 12 (pilot, drop rule, full run, probe);
  - step `math`: parts `check`, `surface`, `matched`, `initial`, `table`, `heldout`, `rep0` and `nomidword` of `probe_surface_and_position.py`.
- `pipeline/RUN_probe_timing_transfer_geometry.py`: the exploratory parts `lead`, `transfer`, `geometry` and `state` of `probe_surface_and_position.py`. `MODELS_TO_RUN` lets four runtimes work side by side.

**Full order for the reported numbers:**
1. 01 → 06.
2. 11: `revision`, `filler`, `verify`, `probe`.
3. `analyses/probe_robustness_checks.py`, with `ACTIVATIONS = "original"` and then `"llama8b_reextract"`.
4. `RUN_probe_main.py`.
5. `RUN_probe_timing_transfer_geometry.py`.
6. 10 for the label validation.

## Pre-registration and exploratory analyses

- **The plan.** `docs/ANALYSIS_PLAN_ARR_2026-11-08.md` and its amendments (`…_AMENDMENT_2026-11-09.md`, `…_AMENDMENT_2026-11-11.md`) were written before the ARR runs. Their SHA-256 hashes are in the `.sha256` files next to them (`sha256sum -c docs/*.sha256`), and the runners log them. The plan also covers analyses whose code is not in this repository (necessity, divergence).
- **Plan-registered probe items:**
  - section 3 (new datasets): script 12;
  - section 4 (MATH items `rep0` and `nomidword`): `probe_surface_and_position.py`.
- **The new-dataset replication did not happen.** Both pilots (Qwen-1.5B, then Llama-8B under the 11-11 amendment) dropped both datasets under the plan's drop rule. The decisions are in `arr_datasets/pilot_decision.json` and `pilot2_decision_llama8b.json`.
- **Exploratory.** Parts `lead`, `transfer`, `geometry` and `state` were decided after earlier results were seen. Each has a dated note in `docs/`, written before its run.

## Reproducing each result

| Result | Run | Read |
|---|---|---|
| Probe table at the stored centre | Qwen: 06 Part A, then Part B. Llama-8B: 11 `probe` | `results_v3/task1_residual_pointfix.json` (Qwen) and `task1_residual_pointfix_llama8b_reextract.json` (Llama-8B): `residual_paired`, CIs |
| Probe table at positions 0 and −1, with CIs; held-out layer check | `RUN_probe_main.py`, step `math` | `probe_surface_position/{model}.json`: `table`, `heldout` |
| Surface form; probe matched on (first-token ID, preceding type); sentence-initial markers | same | `surface`, `matched`, `initial` |
| Repetition control at position 0; tables without mid-word markers (plan section 4) | same | `rep0`, `nomidword` |
| Probe robustness (PCA 50/100/200/none; held-out layer; residual by layer; `arm ~ score + repetition`; repetition-matched subsample; positions −5…+3) | 06, then `probe_robustness_checks.py` | `probe_robustness_checks.json`; per-draw values in `probe_robustness_draws.json` |
| Timing (−25…0), transfer (difficulty, subject), geometry (PCA k, one direction, its stability), work remaining (exploratory) | `RUN_probe_timing_transfer_geometry.py` | `probe_surface_position/{model}.json`: `lead`, `transfer`, `geometry`, `state` |
| New datasets: pilots and drop rule | `RUN_probe_main.py`, step `datasets` (12, phase `pilot`) | `arr_datasets/pilot_decision.json`, `arr_datasets/pilot2_decision_llama8b.json` |
| Attrition and counts | 01, 02, 04 | `reason` field of `labels/{model}/*.json`; revisions per label file; `rejects/{model}_confirmed_filler.json` |
| Trace lengths, truncation | 01 | `response_tokens`, `truncated` in `traces/` |
| GPT-4o precision and recall | 10 | `gpt4o_validation_results.json` |

## Methods details read from the code

- **Probe pipeline:**
  - StandardScaler → PCA-50 → logistic regression, fitted inside each training fold.
  - In each of 100 draws, revisions are randomly subsampled without replacement to the number of fillers.
  - Accuracy comes from stratified five-fold cross-validation over events.
  - **Paired null:** the same pipeline on a random half/half split of that draw's fillers. **Residual** = matched − null, averaged over draws.
- **CV folds are grouped by event, not by problem.** Every event is its own group, so events from the same problem can fall in both training and test folds. The transfer analyses (difficulty and subject splits) are problem-disjoint by construction.
- **GPT-4o labelling (02):**
  - GPT-4o saw 80 whitespace-delimited words before the marker and 80 from the marker on (re-joined with single spaces), plus the problem's difficulty.
  - It did not see the problem statement or the full trace.
  - Settings: `gpt-4o`, temperature 0, confidence threshold 0.8.
- **Preceding type:** the last character before the marker, ignoring spaces and tabs. The categories are start of text, paragraph break, line break, `.?!`, other punctuation or symbol (Unicode P\*/S\*), and word character.
- **Repetition:** the maximum Jaccard similarity over word sets (lowercased `[a-z0-9]+`) between any of up to 6 sentences before the marker (≈900 characters) and up to 6 after it (≈700 characters). The window sizes were set by hand.
- **Positions 0 and −1:** an event is used at a position only if that token lies inside its stored ±30-token window. Per model, 4–14% of events are excluded (5–15% of revisions; Llama-8B the most).

## Known deviations and caveats

- **Candidate cap.**
  - Notebook 02 caps candidates at 50 per trace. When a trace has more, it keeps the first 20, the last 10 and an *unseeded* random 20 from the middle; 22 traces were affected.
  - Notebook 04 re-derives candidates with a plain first-50 cap. As a result, 104 of the 2,156 confirmed fillers sit at positions notebook 02 may not have shown to GPT-4o. All of them were confirmed as filler by notebook 04's separate GPT-4o pass.
- **What text was labelled.**
  - The R1 chat template already ends with `<think>`, so traces never contain the opening tag and `think_content` is empty.
  - Detection and labelling therefore ran on `response_clean`, which is the reasoning plus the final answer.
  - All but 8 of 4,134 verified revisions lie before `</think>`.
- **Byte-level characters in Llama-8B traces.** Every file that analyses text cleans them first (Ġ→space, Ċ→newline, ĉ→tab). The cleaning preserves length, so offsets stay valid.
- **Where the stored window is centred.**
  - Notebooks 03 and 05 convert the word index to a token index approximately ("approximate but sufficient for ±30 token windows"). The word index is the word before the marker.
  - Measured with character offsets, the centre is a median 3–5 tokens before the marker's first token in all four models.
  - `probe_robustness_checks.py` and `probe_surface_and_position.py` locate the marker's true first token with character offsets and run the probe relative to it.
- **Llama-8B window positions.**
  - For the three Qwen models, recomputing the window centre reproduces every stored index.
  - For Llama-8B's original windows it reproduces 3 of 1,021 revision and 2 of 505 filler windows, under every variant tested (`analyses/diagnose_llama8b_window_alignment.py`). Which input the original activations came from is unknown.
  - The Llama-8B probe results therefore come from the re-extraction (`pipeline/11_reextract_llama8b.py`), whose windows reproduce exactly. Nothing original is overwritten.
- **GPT-4o validation export.**
  - Contexts for accepted items are rendered from `full_response` without cleaning byte-level characters, so 15 accepted-pile items were unreadable and labelled UNCLEAR.
  - The export is unchanged so that it reproduces what was labelled.
  - The export window (700 characters per side) is for the annotator's workbook and differs from what GPT-4o saw.
- **New-dataset answer parser (12).** A fallback missed `**Answer: X**`. It was fixed after the first pilot, stored traces were re-scored once, and the old values were kept (`model_answer_v1`, `correct_v1`). The first pilot's decision is unchanged.
- **Fixed during cleaning:** see `CHANGES.md`.
- **Software versions.** Versions for the original runs (01–06) were not recorded. Later runs record their environment in their run manifest.

## Smoke test

```
python smoke_test/run_smoke_test.py          # add --verbose for full output, --keep to keep the data
```

- **What it runs:** every notebook and script, in order, on a throwaway synthetic dataset. This includes the Llama-8B re-extraction, script 12 and both runners, and it checks that the runners' embedded copies match the current scripts.
- **What is replaced:**
  - the models, by a small random PyTorch model;
  - GPT-4o, by deterministic fake verdicts;
  - MATH, by 105 synthetic problems.
- **Static checks:** no file contains an API key, a personal path, leftover code from the retired local/global analysis, or necessity, steering or divergence code.
- **Limits:** it shows that the code runs, not that any number is right.
- **Needs:** `numpy scipy scikit-learn torch joblib openpyxl`. No GPU, internet, Drive or API key.

## Requirements

- Python 3.10+.
- Packages: see `requirements.txt` (`torch`, `transformers`, `datasets`, `numpy`, `scipy`, `scikit-learn`, `joblib`, `openai`, `openpyxl`).
- **Llama-3.1-8B-Instruct** is gated on Hugging Face.
- **Notebooks 02 and 04 and script 12** need `OPENAI_API_KEY` in Colab secrets.

## License

Code: MIT (see `LICENSE`). The MATH, MMLU-Pro and FOLIO datasets and the DeepSeek-R1-Distill and Llama models are used under their own licenses.
