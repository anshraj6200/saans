.PHONY: install data pipeline fast test web

install:            ## Python package + dev and deep-learning extras, and the web app
	pip install -e ".[dev,deep]"
	cd web && npm install

pipeline:           ## Download data, run analysis + all models, export dashboard data and report (~4 min)
	python -m saans.pipeline

fast:               ## Same, without the LSTM (~1 min)
	python -m saans.pipeline --no-deep

test:
	pytest -q

web:                ## Run the dashboard locally at http://localhost:5173/saans/
	cd web && npm run dev
