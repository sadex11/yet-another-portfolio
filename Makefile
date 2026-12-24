VENV := poetry run

setup:
	sh scripts/setup.sh

run:
	$(VENV) streamlit run yap/app.py

sync:
	$(VENV) python -m yap.core.cli sync

status:
	$(VENV) python -m yap.core.cli status

test:
	$(VENV) pytest

lint:
	$(VENV) ruff check yap connectors tests

format:
	$(VENV) black yap connectors tests

.PHONY: setup run sync status test lint format
