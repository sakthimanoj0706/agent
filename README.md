# HackerRank Orchestrate — AI Campaign Decision Agent

A hybrid deterministic + selective-LLM budget allocation agent and independent semantic evaluator built for the **Are the Campaigns Working?** campaign decision problem.

> **Dataset notice:** The competition dataset (`dataset/`, SQLite databases, campaign briefs, creative media, and request CSVs) and private session transcripts are **not included** in this repository and must be supplied separately according to their permitted usage terms.

> **License notice:** No license file is included in this repository; all rights remain reserved unless a license is explicitly added.

---

## 1. Problem Being Solved

Marketing teams manage fixed remaining campaign budgets across multiple ad variants, scopes (market, audience, platform, channel, device, OS, language, age band), and reporting cutoffs (`as_of`). Each request specifies:
- An optimization **objective** (`cost_per_outcome`, `max_confirmed_outcomes`, or `net_value`).
- A hard **secondary metric guardrail** (e.g., `seven_day_uninstall_rate <= 10.0%` or `late_gift_fulfillment_rate <= 6.0%`).
- Spend limits at the request, scope, and `(scope, ad)` levels, plus A/B comparison records, creative assets, and video segment metrics.

The agent must decide which eligible `(ad_variant_id, scope_id)` placements to fund, how much budget to allocate (leaving unsupported spend unallocated), what creative edits or follow-up A/B tests to recommend, and what evidence supports every claim.

---

## 2. Project Overview & Architecture

The implementation uses a **deterministic-first, LLM-assisted candidate selection** architecture where Python retains final authority over all arithmetic, cutoffs, eligibility, spend caps, and schema constraints:

```text
Requests CSV + Read-Only SQLite Stores (8 DBs)
        │
        ▼
[1. Evidence & Report Selector]  (src/orchestrate/evidence/)
        │  - as_of cutoff filtering, placeholder exclusion,
        │    settlement checks, signed replacement & pending-conflict handling
        ▼
[2. Policy, Cap & Candidate Plan Engine]  (src/orchestrate/policy/)
        │  - Scope eligibility, effective ad limits, secondary guardrail,
        │    objective-specific ranking, candidate plans (hold / full / best_per_scope / singles)
        ▼
[3. Selective LLM Decision Layer]  (src/orchestrate/llm/, src/orchestrate/runner.py)
        │  - Invoked only when >= 2 materially different feasible plans or
        │    creative/experiment judgment can change the decision
        │  - Antigravity CLI (`agy -p --output-format json --json-schema`) or OpenCode CLI
        │  - Bounded retries + quota guard + deterministic fallback
        ▼
[4. Second-Implementation Plan Validator]  (src/orchestrate/policy/plan_validator.py)
        │  - Independently recomputes caps, outcomes, and secondary limits
        ▼
output.csv (8-column frozen contract) + traces/*.trace.json + traces/usage_summary.json
        │
        ▼
[5. Independent Semantic Evaluator]  (src/orchestrate/eval/, evaluation/main.py)
        └─ Produces evaluation/evaluation.md and evaluation/usage_report.md
```

---

## 3. Core Components

### Deterministic Decision Engine (`src/orchestrate/policy/`)
- **`caps.py`**: Enforces `case_scopes.eligible == 1`, non-zero positive caps, `ad_limits` effective on or before `as_of`, and `min(request.budget_usd, scope.max_spend_usd, effective_ad_limit.max_spend_usd)`. Ambiguous `remaining_capacity` is never treated as USD without evidence.
- **`engine.py`**: Computes `cost_per_outcome`, `confirmed_outcomes`, and `net_value` across three verified patterns:
  1. Explicit per-unit contribution in request text (`$X per qualifying unit for ad_id`).
  2. Structured `outcome_value_usd * outcomes - spend_usd` (minus `incentive_cost_usd` if present).
  3. Full-budget reservation projections using `floor(reservation_price * outcomes / spend) * (signed_contribution - incentive) - reservation_price` (`status="projected"`, at most one funded reservation, positive `net_value` required).
- **`plan_validator.py`**: Independent second implementation that re-reads `DataStore` directly and rejects any plan violating budget, caps, eligibility, `as_of`, or secondary limits.

### Evidence Retrieval & Report Selector (`src/orchestrate/io/`, `src/orchestrate/evidence/`)
- **`load_sqlite.py` / `load_data.py`**: Opens all 8 SQLite files with `mode=ro` and `PRAGMA query_only=ON`.
- **`graph.py`**: Links scopes, eligible deliveries (`delivery_date <= as_of`), and campaign ads.
- **`report_selector.py`**: Filters `reported_on <= as_of`, excludes placeholder/planning-deck definitions (`dashboard placeholder`, `planning deck`, `estimated from funnel`), checks `settles_on <= as_of`, honors signed replacement/final definitions, and flags later unsettled rows after confirmed rows as `pending` conflicts.

### LLM Reasoning Layer & Antigravity CLI Integration (`src/orchestrate/llm/`, `src/orchestrate/runner.py`)
- **`provider.py` (`AntigravityCLIProvider`, `OpenCodeCLIProvider`)**:
  - Invokes `agy` directly via `subprocess.run(..., shell=False)` with an argument list (`agy -p <prompt> --output-format json --model <model> --disable-slash-commands --print-timeout <t>s --json-schema <schema>`), running in a clean temporary working directory to avoid auto-loading unrelated workspace context.
  - Captures `stdout` and `stderr` separately, handles timeouts and nonzero exits, extracts `structured_output`, and records `input_tokens`, `output_tokens`, `thinking_tokens` (subset of `output_tokens`), and `cache_read_tokens` (subset of `input_tokens`) without double-counting.
  - `check_antigravity_quota` queries `agy usage --json` before new calls and after every 2 calls, halting new calls if remaining quota drops to or below `--quota-stop-pct` (default `35.0%`), on rate-limit errors, or on persistent schema failures.
- **`decision_schema.py` & `packet.py`**:
  - Builds candidate plans (`hold`, `full_rollout`, `best_per_scope`, `single_candidate`) and compact decision packets containing `ad_copy`, `cta`, `media_path`, and `allowed_evidence_ids`.
  - Enforces strict JSON Schema output containing `selected_plan_id`, `action` (`fund | hold | test`), `evidence_source_ids`, and `reasoning` (plus optional `creative_element`, `creative_change`, `experiment`).
  - The model **never** invents allocation amounts, alters calculated metrics, invents evidence IDs, bypasses caps, overrides eligibility, or uses post-cutoff records.
- **`decision_agent.py`**: Executes bounded retries (default `2` attempts) with structured error repair before triggering deterministic fallback.

### Decision Source Distinction (`decision_source` in `traces/*.trace.json`)
Every processed case explicitly records one of three `decision_source` labels:
- **`llm`**: A validated structured response from the LLM selected a feasible candidate plan (or authored a creative/test proposal) and passed `validate_allocations`.
- **`deterministic`**: Selective routing intentionally handled the case deterministically without invoking the LLM (e.g., single feasible plan, hard hold, or quota-guard cutoff).
- **`fallback`**: An LLM call was attempted for the case, failed schema/provider/validator checks after bounded retries, and fell back to the deterministic engine.

*(The pipeline never claims all 500 cases used LLM reasoning, and separates reused validated slice calls from new production calls in `usage_report.md`.)*

### Semantic Evaluator (`src/orchestrate/eval/`, `evaluation/main.py`)
- **`checks.py`**: Structural contract validation (8-column header, single-line JSON arrays, numeric `unallocated_budget_usd`, valid schemas).
- **`semantic.py`**: Independent semantic checks directly against `DataStore` + `RequestRow`:
  1. Report selection and `as_of` cutoff validity.
  2. Primary and secondary metric recalculation (`cost_per_outcome`, `confirmed_outcomes`, `net_value`, percentage rates).
  3. Secondary limit operator and `meets_limit` compliance.
  4. Scope/ad eligibility, delivery existence by `as_of`, spend caps, and single-reservation enforcement.
  5. Evidence reference validity and allocation citation coverage.
  6. A/B contamination flagging (`replenished`, `overlap`, `unlinked roster`, `replay`, `session-keyed`, etc.) and proposed test feasibility checks.
  7. Creative evidence grounding (`media/` file checks, video segments, and creative placement-approval matching).
  8. Budget reconciliation (`sum(allocation_usd) + unallocated_budget_usd == budget_usd`).
  9. Decision rationale consistency (detecting contradictions and false-unconfirmed hold claims).

---

## 4. Installation & Environment Configuration

- **Python**: 3.10 or newer (core pipeline and evaluator use only the Python standard library; `pytest>=9.0.0` is required to run the test suite).
- **Install test dependencies**:
  ```bash
  pip install -r requirements.txt
  ```
- **Environment configuration**:
  Copy `.env.example` to `.env` (or export variables in your shell). Never commit `.env` or real credentials.
  - `ORCHESTRATE_PROVIDER`: `antigravity` (default) or `opencode`
  - `ORCHESTRATE_MODEL`: e.g. `gemini-4-hydrogen-low`
  - `ORCHESTRATE_LLM_POLICY`: `selective` (default), `all`, or `off`
  - `ORCHESTRATE_MAX_NEW_LLM_CALLS`: cap on new selective LLM calls (default `4`)
  - `ORCHESTRATE_QUOTA_STOP_PCT`: quota protection cutoff (default `35.0`)
  - `ORCHESTRATE_DATASET_DIR`: path to your externally supplied dataset directory (default `./dataset`)

---

## 5. Execution & Reproducibility Commands

Supply your own dataset directory (`--dataset-dir /path/to/dataset` or `./dataset`), then run from the repository root:

```bash
# Deterministic-only run (zero LLM calls)
python main.py --dataset-dir ./dataset --no-llm

# Selective hybrid run with Antigravity CLI and quota protection
python main.py --dataset-dir ./dataset --provider antigravity --model gemini-4-hydrogen-low --llm-policy selective --max-new-llm-calls 4 --quota-stop-pct 35

# Run the independent structural + semantic evaluator
python evaluation/main.py --dataset-dir ./dataset --output ./output.csv
```

To replay verified slice decisions deterministically alongside selective execution, pass `--reuse-slice <path-to-verified-slice.json>`.

---

## 6. Test Instructions

Run the standalone unit, synthetic pipeline, and semantic-evaluator tests without needing the competition dataset:

```bash
pytest tests -v
python reliability/self_test.py
```

- When `./dataset` is absent, tests in `tests/test_standalone_agent.py` and code-level tests in `tests/test_pipeline_and_eval.py` execute against in-memory/temporary synthetic SQLite and CSV fixtures, while competition-dataset integration tests in `tests/test_pipeline_and_eval.py` skip cleanly with an explicit reason.
- When `--dataset-dir` / `./dataset` is present, all competition-case tests also execute.

---

## 7. Security Considerations & Known Limitations

- **Security**: All SQLite databases are opened read-only (`mode=ro`, `PRAGMA query_only=ON`). Subprocess invocations use `shell=False` with argument lists to prevent command-line shell injection/truncation. No credentials, API keys, transcripts, or raw competition datasets are stored in this repository.
- **Known Limitations**:
  - Antigravity CLI (`agy`) has a ~21.8K baseline input-token overhead per fresh `-p` session from built-in CLI system/tool context; selective routing (`--llm-policy selective`) and `--quota-stop-pct` are used so quota is reserved for multi-plan or creative/test decisions rather than exhausted on deterministic cases.
  - LLM-authored `reasoning`, `creative_change`, and `experiment` fields are nondeterministic across live model runs, whereas deterministic cases and validated numeric allocations are reproducible.
  - This repository makes no claim regarding competition score or leaderboard ranking.
