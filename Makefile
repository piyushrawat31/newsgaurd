.PHONY: setup demo-data test smoke app eval clean

PYTHON ?= python

setup:
	$(PYTHON) -m pip install -e .

demo-data:
	$(PYTHON) scripts/make_demo_data.py --output-dir data/demo --n 120 --duplicates 10 --seed 42

test:
	$(PYTHON) -m pytest -v tests/

smoke:
	$(PYTHON) -m ng.eval --smoke --n 50

app:
	$(PYTHON) -m ng.app

eval:
	$(PYTHON) -m ng.eval

clean:
	rm -rf data/demo runs/report.json .pytest_cache
