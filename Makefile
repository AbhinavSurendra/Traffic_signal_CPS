PYTHON ?= python

.PHONY: test smoke verify-checkpoint train stress dashboard

test:
	$(PYTHON) -m pytest -q

smoke:
	$(PYTHON) run_experiments.py --train-episodes 8 --eval-seeds 2 --horizon 120 --skip-bellman --output outputs/smoke

verify-checkpoint:
	mkdir -p outputs/reproduced
	cp outputs/final/dqn.pt outputs/reproduced/dqn.pt
	$(PYTHON) run_experiments.py --no-train --eval-seeds 12 --horizon 300 --output outputs/reproduced
	$(PYTHON) scripts/paired_bootstrap.py --metrics outputs/reproduced/episode_metrics.csv --output outputs/reproduced/paired_bootstrap.json

train:
	$(PYTHON) run_experiments.py --train-episodes 180 --eval-seeds 12 --horizon 300 --output outputs/retrained

stress:
	$(PYTHON) stress_test.py

dashboard:
	$(PYTHON) -m pip install -q -r requirements-dashboard.txt
	streamlit run dashboard/app.py
