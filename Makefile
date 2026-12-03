# Task runner for cambox development. `make help` lists the targets.
.DEFAULT_GOAL := help
SHELL := /bin/sh
MEDIAMTX := .tools/mediamtx/mediamtx

help: ## show this help
	@grep -hE '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-16s %s\n", $$1, $$2}'

$(MEDIAMTX): scripts/get_mediamtx.sh
	scripts/get_mediamtx.sh

mediamtx: $(MEDIAMTX) ## download the pinned MediaMTX release into .tools/

samples: ## download the footage the stand uses (MEVA clips and the Café counter segment, about 2 GB) into data/samples/
	scripts/get_samples.sh

streams-build: samples ## remux the sample clips into loopable data/streams/*.mkv
	scripts/build_streams.sh

streams: $(MEDIAMTX) streams-build ## run the RTSP camera emulator on :8554 (Ctrl+C stops it)
	$(MEDIAMTX) configs/mediamtx.yml

debug: ## run cambox on the stand, debug video at http://localhost:8889/debug/<camera>
	uv run cambox run --site configs/site.json --debug

CLIP ?= $(CAM)
replay: ## replay data/streams/$(CLIP).mkv as camera $(CAM), e.g. make replay CAM=yard CLIP=yard_wait
	uv run cambox replay $(CAM) --file data/streams/$(CLIP).mkv --debug-write --events data/events/$(CLIP).jsonl

export: ## build TensorRT FP16 engines for the input sizes in site.json (minutes, on the target GPU)
	uv run cambox export

bench: ## detector benchmark, PyTorch vs TensorRT, prints a Markdown table
	uv run tools/bench.py

HOURS ?= 12
SOAK_ARGS ?=
soak: ## run the box for $(HOURS) h, sampling memory, CPU and GPU every minute into data/soak/ (SOAK_ARGS=--mem-log adds the memory breakdown)
	uv run tools/soak.py --hours $(HOURS) $(SOAK_ARGS) -- --no-telegram

MINUTES ?= 15
latency: ## send looped yard arrivals to Telegram for $(MINUTES) min, print alert-to-message times
	uv run tools/latency.py --minutes $(MINUTES)

SOAK_CSV ?= $(lastword $(sort $(wildcard data/soak/*.csv)))
soak-report: ## summary and chart of the latest soak run (or SOAK_CSV=path)
	uv run tools/soak_report.py $(SOAK_CSV)

test: ## run the test suite
	uv run pytest -q

image: ## build the production Docker image (docs/deploy.md)
	docker compose build

.PHONY: help mediamtx samples streams-build streams debug replay export bench soak latency soak-report test image
