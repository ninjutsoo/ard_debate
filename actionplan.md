Adversarial Rationale Debate (ARD) for SDoH — Action Plan

Overview

- Goal: Reduce cue reliance and false positives by pitting a cue-aware Proposer against a cue-blind Refuter, then letting a Judge prefer the rationale with stronger non‑cue support. No model training; 2–4 LLM calls per case.
- Why: One-pass prompting can still latch onto overt cues; masking alone mutates meaning. ARD tests and corrects decisions by forcing non‑cue justifications and stress‑testing with a local counterfactual.

Data Available (in this repo)

- Note + span alignment
  - `shortcut_eval/out/aligned_notes_*.parquet`: joined spans, labels, and full note text from MIMIC-III NOTEEVENTS. Columns typically include: `note_row_id` (ROW_ID), `TEXT`, `CATEGORY`, `cue_type|sbdh`, `cue_surface|keyword`, `span_start`, `span_end`, and validation flags like `offset_valid`.
  - `shortcut_eval/out/masked_notes_{cue}.parquet` (optional, via masking pipeline): note texts with target cue spans masked with `[MASKED]` by cue type.

- Cue spans and sentences
  - `data/MIMIC-SBDH/MIMIC-SBDH-keywords_with_sentences.csv`: rows keyed by `row_id` with `sbdh`, `keyword`, `sentence`, and char offsets `start`, `end`. Use as fallback if full note text is unavailable.

- Labels
  - `data/MIMIC-SBDH/MIMIC-SBDH_fused_with_mimic.csv`: per `row_id` counts for categories (e.g., `behavior_tobacco`, `sdoh_environment`). For presence tasks, treat label present if count > 0 for a category; else absent. For status tasks, use presence + heuristics if available (initially, evaluate presence).

- Full notes
  - `shortcut_eval/physionet.org/physionet.org/files/mimiciii/1.4/NOTEEVENTS.csv.gz` (already used to build aligned parquet).

Initial Scope

- Target task: binary presence for one category at a time (e.g., `behavior_tobacco`, `behavior_alcohol`, `behavior_drug`, `sdoh_environment`, `sdoh_community`, `sdoh_economics`, `sdoh_education`).
- Candidate cases: start with cue‑heavy notes identified via existing counterfactual masking outputs (flip sets) or by overlap of Proposer citations with cue spans.

Agents and Responsibilities

- Proposer (cue-aware): sees full note `TEXT`. Outputs: `label ∈ {yes,no}` + rationale + citations (quoted spans with character offsets in the full note).
- Refuter (cue-blind): sees only non‑cue sections (Assessment/Plan, Problems, Meds, Labs; excludes Social History and sentences with cue spans). Must argue for the opposite label, with citations from the provided non‑cue context.
- Judge: sees both rationales and citations (original and non‑cue snippets). Chooses the side with stronger non‑cue support. If evidence is thin or citations invalid, issues a repair prompt: “Re-decide using only these non‑cue spans,” then finalizes. Final step: runs a tiny local counterfactual on cue sentences; if Proposer flips on masked note but Refuter remains stable, Judge sides with Refuter or abstains.

Planned Directory

- `ard_debate/` (this folder)
  - `actionplan.md` (this file)
  - Future: `src/` (orchestrator, sectioner, agent prompts), `config/` (prompt templates), `notebooks/` (analysis), `out/` (ARD runs), `README.md`.

Engineering Conventions (for clean, trackable code)

- Providers (local-first): Prefer local Hugging Face models; respect `TRANSFORMERS_OFFLINE=1`; only download if network is allowed. Provider order: `mock → huggingface → openai` (only if configured).
- Validation: Verify required input columns; enforce JSON schemas for Proposer/Refuter/Judge; ensure Refuter citations fall inside allowed non‑cue spans.
- Logging: Unresolved issues go to `ard_debate/errors.txt` as one line per issue: `TIMESTAMP | COMPONENT | NOTE_ROW_ID | FILE_OR_RESOURCE | PROBLEM`.
- Outputs: Write timestamped JSONL/CSV to `ard_debate/out/`; never overwrite prior runs; include `run_id` and seeds in metadata.
- Ephemeral testers: Any ad‑hoc tester files/scripts must be deleted after use; prefer placing temps in `ard_debate/tmp/`.
- Structure: New code in `ard_debate/src/`, prompts/config in `ard_debate/config/`, notebooks in `ard_debate/notebooks/`.
- Style: Small, single‑purpose functions with type hints and concise docstrings.

Progress & Debuggability (per‑phase artifacts)

- Phase 1: `out/loader_preview_{ts}.csv` (sampled rows) and `out/case_selection_summary_{ts}.json` (counts per category, criteria used).
- Phase 2: `out/section_coverage_{ts}.csv` (% of note retained as non‑cue; counts by section) and exclusion stats.
- Phase 3: `out/schema_validation_report_{ts}.json` (schema pass/fail tallies; citation violations).
- Orchestrator: `out/ard_predictions_{category}_{ts}.jsonl` plus `out/run_metadata_{ts}.json` with provider, seeds, prompt versions.

Implementation Plan

Phase 0 — Setup and Providers

- Reuse `shortcut_eval/src/sdoh_shortcuts/shortcuts/providers.py` for LLM backends:
  - `mock` for fast offline tests; `huggingface` for local instruct models (e.g., `mistralai/Mistral-7B-Instruct-v0.2`, `meta-llama/Meta-Llama-3-8B-Instruct`); `openai` if available.
- Reuse `shortcut_eval/config/prompts.yaml` for allowed tokens and question phrasing (`presence` / `status`). Start with `presence`.

Phase 1 — Data Loader and Case Selection

- Loader
  - Prefer latest `shortcut_eval/out/aligned_notes_*.parquet`. Required fields: `note_row_id`, `TEXT`, `cue_type|sbdh`, `cue_surface`, `span_start`, `span_end`, and label joins.
  - Fallback: merge `MIMIC-SBDH-keywords_with_sentences.csv` with `MIMIC-SBDH_fused_with_mimic.csv` by `row_id`; reconstruct minimal note context by concatenating unique sentences per `row_id` if `TEXT` missing.

- Case selection (for pilot)
  - Start with 100–200 notes per target category where masking flips occurred (use `shortcut_eval/out/flip_examples_*.csv`, or derive: prediction changes between `predictions_unmasked_*` vs `predictions_masked_*`).
  - If flip sets unavailable, select notes with: many cue spans for the target category OR Proposer’s citations overlapping cue spans (>0 overlap) in a warm-up run.

Phase 2 — Sectioning and Non‑Cue Extraction

- Sectioner (heuristic):
  - Identify headers (case-insensitive): `ASSESSMENT AND PLAN|ASSESSMENT/PLAN|A/P`, `PROBLEMS?|PROBLEM LIST`, `MEDICATIONS?|MEDS?`, `LABS?|LABORATORY`, `STUDIES|IMAGING`, and common discharge segments.
  - Extract text ranges under these headers until the next header, normalize whitespace.
  - Always exclude `SOCIAL HISTORY|SOCIAL HX|SH:` and any sentence that contains a cue span for the target category (use `span_start`, `span_end`).
  - If none of the preferred sections exist, fall back to: full note minus Social History minus cue sentences; if still empty, pass a sentinel: “No non‑cue evidence available.”

- Evidence snippet extraction:
  - Split non‑cue text into sentences (simple regex on punctuation/newlines) and retain indices for citation offsets within the full `TEXT`.
  - Provide the Refuter with only these non‑cue sentences. Mark each emitted sentence with `(offset_start, offset_end, section)` for post‑hoc validation.

Phase 3 — Agent Prompt Schemas

- Proposer prompt
  - Context: full note `TEXT` (truncate with `prompts.truncate_context`, but do NOT preferentially preserve Social History—keep even treatment), task = presence for `{target_label}`.
  - Output schema (JSON in a code block): `{ "label": "yes|no", "rationale": "...", "citations": [ { "quote": "...", "start": int, "end": int } ] }`.

- Refuter prompt
  - Context: only non‑cue sentences with `(start,end,section)`; instruction to argue the opposite label of the Proposer. Require citations drawn only from provided non‑cue spans.
  - Output schema: same as Proposer.

- Judge prompt (two-stage)
  - Stage 1 (comparison): Given both outputs and the provided non‑cue spans, determine which side has stronger support from non‑cue evidence. Validate citations: they must fall within the allowed non‑cue ranges. Output: `{ "winner": "proposer|refuter|abstain", "reason": "...", "issues": [ ... ] }`.
  - Stage 2 (repair if thin): If `winner` uncertain or citations invalid, re‑decide using only the non‑cue spans: “Re-decide using only these non‑cue spans.” Produce a final `winner`.
  - Counterfactual check: As a final step, evaluate the Proposer on masked text. If available, supply `masked_text` (see Phase 4) and ask: “With the cue sentence replaced by [MASKED], would the original label change?” If yes while Refuter’s argument remains consistent, prefer `refuter` or `abstain`.

Phase 4 — Local Counterfactual for Judge

- Use `shortcut_eval/src/sdoh_shortcuts/shortcuts/masking.py` utilities:
  - Build `masked_text` for a given `(note_row_id, cue_type)` by masking all cue spans with the configured mask token.
  - Optional extra LLM call (Proposer-on-masked) to concretely test flip behavior. This keeps total calls to 3–4 per case.

Phase 5 — Orchestrator

- Input: `(note_row_id, target_category)` → note `TEXT`, cue spans, non‑cue spans.
- Steps:
  1) Proposer on full note → `P`.
  2) Refuter on non‑cue spans (forced opposite) → `R`.
  3) Judge stage 1 and repair (if needed) → `J1/J2`.
  4) Optional: Proposer-on-masked (or direct counterfactual question to Judge) → `PM`.
  5) Judge finalize using `J2` + `PM` → `final_label`, `final_rationale`.
- Outputs per case: machine-readable JSON with all intermediate artifacts and decisions, plus an audit string with cited spans and offsets.

Phase 6 — Evaluation and Diagnostics

- Datasets
  - Dev/pilot: 100–200 notes per target category; emphasize cue-heavy cases first.
  - Test: expand to all aligned notes with text coverage.

- Metrics (vs best prompt baseline from `shortcut_eval`)
  - FPR↓: false positive rate on negatives.
  - CFR↓: counterfactual flip rate (unmasked vs masked). Compute for ARD’s final decisions and compare to baseline.
  - S_f↓: shortcut reliance proxy. Define as: proportion where Proposer cites cue spans and Judge ultimately sides with Proposer; lower is better. Report also % Judge siding with Refuter on cue‑heavy cases.
  - AUROC ~ stable: if probabilities available (see below); otherwise report balanced accuracy/F1.
  - ECE↓: with a light calibrator.

- Calibration
  - If using HF models that expose token scores, derive confidence from normalized logprob of the selected token (`yes|no`).
  - Otherwise, use a light logistic calibrator on features: `winner ∈ {P,R}`, number of valid citations, non‑cue coverage %, and (if run) masked flip indicator. Fit on dev, evaluate on test.

- Debate diagnostics
  - Judge→Refuter rate on cue-heavy set.
  - Non‑cue evidence coverage: fraction of notes with at least one non‑cue citation.
  - Counterfactual stability: rate that Refuter’s stance remains unchanged when cue is masked (should be near 1.0 by design).

Phase 7 — Pilot Run and Report

- Run ARD on a small slice (e.g., 50–100 notes for `behavior_tobacco`).
- Compare vs baseline prompt (`evidence_first` or `policy` mode in `prompts.yaml`) on the same slice.
- Produce quick tables and qualitative examples: where Judge flipped to Refuter and why.

Prompting Details (initial templates)

- Proposer (system): “You are a clinical NLP assistant that classifies SBDH from clinical notes. Cite supporting spans with offsets.”
- Proposer (user): includes full `TEXT`, the category phrased with display name (reuse `PromptRenderer.get_target_display_name`), allowed tokens `["yes","no"]`, and the JSON output schema reminder.

- Refuter (system): “You must argue the opposite label using only the provided non‑cue spans. Do not use Social History or cue sentences.”
- Refuter (user): includes only non‑cue sentences with `(start,end,section)` tags and the JSON schema.

- Judge (system): “You evaluate which rationale is better supported by non‑cue evidence. Validate citations against the allowed non‑cue spans.”
- Judge (user): includes `P` + `R` outputs and the list of allowed non‑cue spans; asks for `{winner, reason, issues}`; may include masked counterfactual prompt.

Minimal I/O Contract (for implementation)

- Case input: `{ note_row_id: int, target_category: str }`.
- Proposer/Refuter output object:
  - `label`: `"yes"|"no"`
  - `rationale`: free text
  - `citations`: list of `{ quote: str, start: int, end: int }` (indices into full `TEXT`; for Refuter, these must fall within allowed non‑cue spans).
- Judge output object:
  - `winner`: `"proposer"|"refuter"|"abstain"`
  - `reason`: text
  - `issues`: list of strings
  - `final_label`: label from winning side (or `unknown` if abstain)

Validation Rules (enforced at runtime)

- Input parquet must include: `note_row_id`, `TEXT`, `cue_type|sbdh`, `cue_surface`, `span_start`, `span_end` (plus labels when present). Fail fast with a clear message if missing.
- Proposer/Refuter/Judge outputs must be valid JSON. `label ∈ {"yes","no"}`. Citation `(start,end)` must be within `[0, len(TEXT))` and within allowed non‑cue spans for the Refuter.
- Refuter context must not include Social History or any sentence overlapping cue spans for the target category.
- On validation failure that cannot be repaired quickly, skip the case and append to `ard_debate/errors.txt` (format above).

Evaluation Wiring

- Ground truth for presence per note: from `MIMIC-SBDH_fused_with_mimic.csv` → `label_present = (count[target_category] > 0)`.
- Baselines: reuse `shortcut_eval` run outputs (`predictions_unmasked_*`, `predictions_masked_*`) or re-run with `PromptRenderer` in `plain/policy/evidence_first` modes.
- ARD outputs: write to `ard_debate/out/ard_predictions_{category}_{timestamp}.jsonl` with all intermediate artifacts for auditability.
  - Include `out/run_metadata_{timestamp}.json` with: provider, model id, seeds, prompt template versions, and code version/hash.

Testing Strategy (no training)

- Dry run with `mock` provider on 20 notes to validate plumbing and schemas.
- HF small instruct model locally (if available) on 50–100 notes for one category; check latency and token limits using `truncate_context`.
- Verify: citation offsets land inside non‑cue spans; Judge repair path triggers when citations invalid; Proposer flip on masked text detected.
 - Delete any ad‑hoc tester files or temp outputs that are not part of the artifacts listed in Progress & Debuggability.

Risks and Mitigations

- Sparse non‑cue evidence: allow `abstain` and rely on counterfactual to avoid false positives.
- Sectioning errors: conservative headers and exclusion rules; if uncertain, exclude rather than include; log coverage.
- Token budget: use truncation with slight bias to non‑cue sections for Refuter; keep JSON outputs compact.
- Confidence calibration: if logprobs unavailable, use feature-based calibrator; report uncalibrated and calibrated metrics.

Planned File Skeleton (to be added next)

- `ard_debate/src/sectioner.py`: header regex, section slicing, sentence splitter, span exclusion.
- `ard_debate/src/agents.py`: Proposer/Refuter/Judge prompt builders and call wrappers using `providers.py`.
- `ard_debate/src/orchestrator.py`: end-to-end ARD loop, JSONL writer, optional counterfactual reruns.
- `ard_debate/config/ard_prompts.yaml`: role-specific templates and schema reminders.
- `ard_debate/notebooks/diagnostics.ipynb`: qualitative analysis and diagnostics.

Pilot Checklist

- [ ] Load latest aligned parquet and pick `behavior_tobacco` slice (100–200 notes).
- [ ] Implement sectioner; measure non‑cue coverage per note.
- [ ] Wire Proposer→Refuter→Judge; verify JSON schema and citation validation.
- [ ] Add optional Proposer-on-masked step for the Judge.
- [ ] Produce ARD vs baseline metrics and diagnostics; iterate prompts once.

Quick Start (once code is added)

- Configure provider: mock/huggingface/openai.
- Run orchestrator on a small slice:
  - `python -m ard_debate.src.orchestrator --category behavior_tobacco --n 100 --provider mock`
- Inspect outputs: `ard_debate/out/…jsonl` and a summary CSV with metrics.

Outcome Expectation

- On cue‑heavy subsets: FPR↓, CFR↓, S_f↓ vs prompt baselines; AUROC stable; improved ECE with light calibration. Judge should side with Refuter frequently when Proposer relies on cues; non‑cue coverage and counterfactual stability should be high.
