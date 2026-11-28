# Task runner for cambox development. `make help` lists the targets.
.DEFAULT_GOAL := help
SHELL := /bin/sh
MEDIAMTX := .tools/mediamtx/mediamtx

help: ## show this help
	@grep -hE '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-16s %s\n", $$1, $$2}'

$(MEDIAMTX): scripts/get_mediamtx.sh
	scripts/get_mediamtx.sh

mediamtx: $(MEDIAMTX) ## download the pinned MediaMTX release into .tools/

streams-build: ## remux the MEVA clips into loopable data/streams/*.mkv
	scripts/build_streams.sh

streams: $(MEDIAMTX) streams-build ## run the RTSP camera emulator on :8554 (Ctrl+C stops it)
	$(MEDIAMTX) configs/mediamtx.yml

.PHONY: help mediamtx streams-build streams
