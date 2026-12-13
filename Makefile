.PHONY: lint typecheck security complexity test test-unit coverage quality precommit

SRC := domain application adapters infrastructure
UV := uv run --frozen

lint:
	$(UV) ruff check $(SRC) tests main.py

typecheck:
	$(UV) mypy $(SRC) main.py

security:
	$(UV) bandit -r $(SRC) main.py -ll

complexity:
	@output=$$($(UV) radon cc $(SRC) --min C -s); \
	if [ -n "$$output" ]; then echo "$$output"; exit 1; fi

test:
	$(UV) pytest -v

test-unit:
	$(UV) pytest -v -m "not e2e"

coverage:
	$(UV) pytest --cov --cov-report=term-missing

quality: lint security complexity typecheck coverage

precommit: lint typecheck security
