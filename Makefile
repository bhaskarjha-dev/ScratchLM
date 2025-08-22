.PHONY: setup check test demo data run-pretrain run-ablation clean

PYTHON := uv run --no-sync python

setup:
	uv sync --all-groups

test:
	$(PYTHON) -m scratchlm.tasks test

check:
	$(PYTHON) -m scratchlm.tasks check

demo:
	$(PYTHON) -m scratchlm.tasks demo

data:
	$(PYTHON) -m scratchlm.tasks data

run-pretrain:
	$(PYTHON) -m scratchlm.tasks run-pretrain

run-ablation:
	$(PYTHON) -m scratchlm.tasks run-ablation

clean:
	$(PYTHON) -m scratchlm.tasks clean
