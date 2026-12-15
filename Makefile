# One-command entry points. `make up` = everything from a fresh clone.
-include .env
export

GIT_SHA := $(shell git rev-parse HEAD 2>/dev/null || echo unknown)
export GIT_SHA
RUN := uv run

.PHONY: up env install db data prepare level1 train evaluate review-dev error-analysis grouping-comparison late-batch predict-test score load link explain api test lint down clean

up: env install db data prepare level1 train load link api   ## full run on a fresh clone

env:
	@test -f .env || cp .env.example .env

install:
	uv sync --frozen

db:                     ## start Postgres and apply migrations
	docker compose up -d --wait db
	$(RUN) python -m prl.db migrate

data:                   ## generate synthetic data and (re)create the split
	$(RUN) python -m prl.generate
	$(RUN) python -m prl.split

prepare:                ## adapt + normalise all sources
	$(RUN) python -m prl.prepare

level1:                 ## Level 1 report on dev (reports/level1_dev.json)
	$(RUN) python -m prl.pipeline level1

train:                  ## Level 2: train on train, calibrate + tune on dev
	$(RUN) python -m prl.pipeline train

evaluate:               ## dev metrics, error slices and ablation (reports/level2_dev.json)
	$(RUN) python -m prl.pipeline evaluate-dev

review-dev:             ## review-queue size on dev and what a reviewer could fix
	$(RUN) python -m prl.pipeline review-dev

error-analysis:         ## sample dev errors, cause breakdown, stratified F1 -> docs/error-analysis.md
	$(RUN) python -m prl.error_analysis

grouping-comparison:    ## compare min_cut vs avg_linkage grouping on dev -> reports/grouping_comparison.json
	$(RUN) python -m prl.grouping

late-batch:             ## kickoff: generate a late batch, link it incrementally, evaluate
	$(RUN) python -m prl.generate --late-batch 4000
	$(RUN) python -m prl.late link
	$(RUN) python -m prl.late evaluate

predict-test:           ## sealed test predictions (run once, at the end)
	$(RUN) python -m prl.pipeline predict-test

score:                  ## re-score the committed predictions file against regenerated truth
	$(RUN) python -m prl.score predictions/test_predictions.csv

load:                   ## load all records into source_record
	$(RUN) python -m prl.db load

link:                   ## link every stored record, write entity + links
	$(RUN) python -m prl.db link

explain:                ## EXPLAIN ANALYZE before/after indexes -> docs/query_plans/
	$(RUN) python -m prl.db explain

api:                    ## build and start the API container on :8000
	docker compose up -d --build api

test:
	$(RUN) pytest -q

lint:
	$(RUN) ruff check src tests

down:
	docker compose down

clean:
	docker compose down -v
	rm -rf data/raw data/interim data/late data/truth.parquet data/splits/split.parquet models/*.joblib
