.PHONY: setup check test demo data run-pretrain run-ablation run-scale run-sft run-grpo run-sft-control eval evidence clean

PYTHON := uv run --no-sync python
SPLIT ?= heldout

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

run-scale:
	$(PYTHON) -m scratchlm.tasks run-scale

run-sft:
	$(PYTHON) -m scratchlm.tasks run-sft

run-grpo:
	$(PYTHON) -m scratchlm.tasks run-grpo

run-sft-control:
	$(PYTHON) -m scratchlm.tasks run-sft-control

eval:
	$(PYTHON) -m scratchlm.tasks eval --split $(SPLIT)

evidence:
	$(PYTHON) -m scratchlm.tasks evidence

clean:
	$(PYTHON) -m scratchlm.tasks clean
