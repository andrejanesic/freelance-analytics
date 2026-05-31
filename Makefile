.PHONY: install scrape-mkt scrape-board-a scrape-board-b scrape-daemons test lint format notebook

install:          ## Install deps (incl. dev) via Poetry
	poetry install
	poetry run python -m spacy download en_core_web_sm

scrape-mkt:       ## Marketplace talent search: make scrape-mkt Q="python developer" R=1-10
	poetry run scrape-marketplace -t talent-search -q "$(Q)" -r "$(R)"

scrape-board-a:   ## Job Board A polling daemon
	poetry run scrape-board-a

scrape-board-b:   ## Job Board B polling daemon
	poetry run scrape-board-b

scrape-daemons:   ## Run both polling daemons in the background
	poetry run scrape-board-a & poetry run scrape-board-b &

test:             ## Run the test suite
	poetry run pytest -q

lint:             ## Lint with ruff
	poetry run ruff check src tests

format:           ## Auto-format with black + ruff import sort
	poetry run black src tests
	poetry run ruff check --fix src tests

notebook:         ## Launch Jupyter for the analysis notebook
	poetry run jupyter lab notebooks/
