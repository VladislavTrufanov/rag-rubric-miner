.PHONY: install lint typecheck test check datasets golden demo calibrate

install:
	uv pip install -e ".[dev]"

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

typecheck:
	mypy src tests scripts

test:
	pytest --cov=rag_rubric_miner --cov-report=term-missing

check: lint typecheck test

datasets:
	python scripts/build_eval_sets.py --out-dir evals

golden:
	rubric-miner run evals/golden_set.jsonl --rubric configs/rubrics/rag_qa_v1.yaml --out-dir reports/golden --fail-under 0.0

demo:
	rubric-miner run evals/demo_logs.jsonl --rubric configs/rubrics/rag_qa_v1.yaml --out-dir reports/latest --fail-under 0.40

calibrate:
	rubric-miner calibrate --verdicts reports/golden/verdicts.jsonl --annotations evals/golden_annotations.jsonl --rubric configs/rubrics/rag_qa_v1.yaml