#!/usr/bin/env bash
# Run both polling daemons in the background. The marketplace scraper is run
# on demand with a query, e.g.:
#   poetry run scrape-marketplace -t talent-search -q "python developer" -r 1-10
set -euo pipefail

poetry run scrape-board-a &
poetry run scrape-board-b &
wait
