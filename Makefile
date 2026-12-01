PY ?= python3

.PHONY: install up down status test evals baseline job usage audit
install:        ## create .venv and install the versions this was tested with
	$(PY) -m venv .venv && .venv/bin/pip install -q -r requirements.txt && .venv/bin/pip install -q -e . --no-deps
up:             ## start all five services (Ctrl+C to stop)
	.venv/bin/python scripts/dev.py
down:           ## stop services started in the background
	.venv/bin/python scripts/dev.py stop
status:
	.venv/bin/python scripts/dev.py status
test:           ## unit tests: in-process, no services needed
	.venv/bin/python -m pytest -q
evals:          ## golden evals against the running stack, with the gate
	.venv/bin/python -m aiplat.evals.run
baseline:       ## record the current eval run as the baseline
	.venv/bin/python -m aiplat.evals.run --save-baseline
job:            ## run the unattended (scheduled) agent once
	.venv/bin/python -m aiplat.agent.unattended
usage:          ## LLM spend by team
	curl -s http://127.0.0.1:8001/v1/usage | $(PY) -m json.tool
audit:          ## latest MCP gateway audit records
	curl -s "http://127.0.0.1:8002/audit?limit=20" | $(PY) -m json.tool
