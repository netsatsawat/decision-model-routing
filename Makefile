# make check runs offline and free. run-api calls OpenAI's API and costs money: about
# $6.80 for my full run (see README). The embed router needs numpy (requirements.txt),
# so PY picks a Python that has it.
PY ?= .venv/bin/python
.PHONY: check analyze analyze-banking data run-api data-banking run-banking

check:
	python3 --version
	python3 -m unittest discover -s tests -v
	python3 analyze.py --check
	python3 analyze_banking.py --check

analyze:
	python3 analyze.py

analyze-banking:
	python3 analyze_banking.py

data:
	python3 -I prepare.py data/clinc/data_full.json data/clinc/domains.json data/

data-banking:
	python3 -I prepare_banking.py data/banking77/train.csv data/banking77/test.csv \
		data/clinc/data_full.json data/items.jsonl data/banking/

run-api:
	for s in 0 1 2 3; do $(PY) run.py --arms llm_luna llm_sol llm_luna_medium dm_api embed --split test --passes 1 2 --shard $$s --shards 4 --max-cost 2.2 & done; \
	$(PY) run.py --arms dm_api embed --split val --passes 1 2 --max-cost 0.3 & wait
	for s in 0 1 2 3; do $(PY) run.py --arms llm_luna_none --split test --passes 1 2 --shard $$s --shards 4 --max-cost 0.2 & done; wait

# The bank test (docs/banking-design.md). About $6.30 in API calls for my run.
run-banking:
	for s in 0 1 2 3; do $(PY) run.py --suite banking --split test --passes 1 2 --shard $$s --shards 4 --max-cost 1.75 & done; \
	$(PY) run.py --suite banking --arms dm_api dm_api_scope embed --split val --passes 1 2 --max-cost 0.3 & wait
