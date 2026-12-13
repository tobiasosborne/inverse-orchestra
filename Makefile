PYTHON ?= python
RUFF ?= ruff
export OMP_NUM_THREADS ?= 2
export OPENBLAS_NUM_THREADS := 1

.PHONY: check lint test check-repo models demo miniature players
check: check-repo lint test

check-repo:
	$(PYTHON) -m scripts.check_repository

lint:
	$(RUFF) check .
	$(RUFF) format --check .
	@for script in */reproduce.sh; do bash -n "$$script" || exit 1; done

test:
	$(PYTHON) -m pytest -q

models:
	$(PYTHON) -m scripts.fetch models

demo:
	$(PYTHON) -m scripts.demo

miniature:
	$(PYTHON) -m scripts.miniature

players:
	$(PYTHON) -m scripts.players
