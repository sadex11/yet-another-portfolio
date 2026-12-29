VENV := poetry run

setup:
	sh scripts/setup.sh

run:
	$(VENV) python -m streamlit run yap/app.py

sync:
	$(VENV) python -m yap.core.cli sync

status:
	$(VENV) python -m yap.core.cli status

test:
	$(VENV) pytest

lint:
	$(VENV) ruff check yap connectors tests evals

format:
	$(VENV) black yap connectors tests evals

.PHONY: setup run sync status test lint format
