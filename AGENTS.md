# AGENTS.md — Engineering Constitution for `rag-rubric-miner`

## 1. Mission & Specification Reference
Read `docs/SPEC.md` before proposing any architectural or logic changes.
`rag-rubric-miner` is a CLI quality-gate and failure-discovery pipeline for English RAG systems:
1. `det_checks.py` — Zero-cost deterministic checks (`EMPTY_OR_SHORT`, `LENGTH_EXCEEDED`, `INVALID_CITATION`, `TEMPLATE_LEAK`, `NON_ENGLISH_DRIFT`).
2. `judge.py` — Calibrated LLM-as-a-Judge (`gemma-4-31b-it`, `temperature=0.0`) scoring `faithfulness`, `completeness`, and `abstention` on a 1–3 scale.
3. `miner.py` — Embeds failure critiques (`embedding-2`) and clusters them via cosine `AgglomerativeClustering`.
4. `calibration.py` — Computes Quadratic Weighted Cohen's Kappa (target >= 0.75), Spearman rho, and Macro-F1 against `evals/golden_set.jsonl`.

## 2. Non-Negotiable Invariants
- **Single Source of Truth:** All cross-module payloads MUST use models from `src/rag_rubric_miner/schemas.py`. Never pass untyped `dict` objects between pipeline stages.
- **Deterministic First:** Never invoke an LLM for checks solvable via Python, regex, or Pydantic validation. Traces failing `det_checks.py` MUST skip `judge.py`.
- **Reasoning Before Score:** Never reorder fields in `CriterionJudgement`; `reasoning` must always precede `score`.
- **Cluster Critiques, Not Questions:** `miner.py` must embed `FailureItem.critique_text`, never raw `RagTrace.question`.
- **Cache All External Calls:** Every LLM and embedding request must go through `cache.py` (SQLite keyed by SHA-256 of normalized request + model + rubric version).
- **Offline Unit Tests:** `pytest` must run in `< 2s` with zero network calls using mocked clients in `tests/conftest.py`.

## 3. Verification Commands
Run `make check` after every code edit. All three tools must exit `0`:
- `ruff check src tests && ruff format --check src tests`
- `mypy src tests`
- `pytest --cov=rag_rubric_miner`

## 4. Coding & TDD Protocol
1. **Plan First:** Before creating or modifying a module, present the interface, edge cases, and test plan. Wait for approval before writing implementation code.
2. **Red-Green-Refactor:** Write failing unit tests in `tests/test_<module>.py` (normal cases + >=3 edge cases) BEFORE writing implementation in `src/rag_rubric_miner/<module>.py`.
3. **No Silent Bypasses:** Never add `# type: ignore`, `# noqa`, `Any`, or weaken test assertions without explicit human approval.
4. **Logging & CLI:** Use `logging` inside `src/rag_rubric_miner/`; reserve `typer.echo` strictly for `cli.py`. Keep modules focused and under 250 lines.