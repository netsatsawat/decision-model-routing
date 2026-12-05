# make check runs offline and free. run-api calls OpenAI's API and costs money: about
# $6.80 for our full run (see README). The embed router needs numpy (requirements.txt),
# so PY picks a Python that has it.
PY ?= .venv/bin/python
.PHONY: check analyze data run-api

check:
	python3 --version
	python3 -m unittest discover -s tests -v
	python3 analyze.py --check

analyze:
	python3 analyze.py

data:
	python3 -I prepare.py data/clinc/data_full.json data/clinc/domains.json data/

run-api:
	for s in 0 1 2 3; do $(PY) run.py --arms llm_luna llm_sol llm_luna_medium dm_api embed --split test --passes 1 2 --shard $$s --shards 4 --max-cost 2.2 & done; \
	$(PY) run.py --arms dm_api embed --split val --passes 1 2 --max-cost 0.3 & wait
	for s in 0 1 2 3; do $(PY) run.py --arms llm_luna_none --split test --passes 1 2 --shard $$s --shards 4 --max-cost 0.2 & done; wait
