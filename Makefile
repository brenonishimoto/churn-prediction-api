.PHONY: help install train start test lint check clean

ifeq ($(OS),Windows_NT)
  VENV_BIN := .venv/Scripts
  PYTHON := $(VENV_BIN)/python.exe
  PIP := $(VENV_BIN)/pip.exe
  UVICORN := $(VENV_BIN)/uvicorn.exe
  PYTEST := $(VENV_BIN)/pytest.exe
  RUFF := $(VENV_BIN)/ruff.exe
else
  VENV_BIN := .venv/bin
  PYTHON := $(VENV_BIN)/python
  PIP := $(VENV_BIN)/pip
  UVICORN := $(VENV_BIN)/uvicorn
  PYTEST := $(VENV_BIN)/pytest
  RUFF := $(VENV_BIN)/ruff
endif

.DEFAULT_GOAL := help

help: ## Show available commands
	@echo "Available commands:"
	@echo "  make install  - Create virtual environment (.venv) and install dependencies"
	@echo "  make train    - Run data cleaning, 5-fold CV training, and export artifacts"
	@echo "  make start    - Start the FastAPI development server with hot-reload"
	@echo "  make test     - Run the pytest unit and integration test suite"
	@echo "  make lint     - Run Ruff static code checks"
	@echo "  make check    - Run linter and full test suite"
	@echo "  make clean    - Remove local pytest, Ruff, and Python cache directories"

install: ## Create .venv and install project dependencies
	python -m venv .venv
	$(PIP) install -r requirements.txt

train: ## Train, compare models, and export model.joblib + metrics.json
	$(PYTHON) -m src.models.train

start: ## Run FastAPI server locally with reload
	$(UVICORN) src.api.main:app --reload

test: ## Run unit and integration tests
	$(PYTEST)

lint: ## Run Ruff linter across the project
	$(RUFF) check .

check: lint test ## Run linter and test suite

clean: ## Remove local cache directories
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['.pytest_cache', '.ruff_cache']]; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__') if '.venv' not in p.parts]"
