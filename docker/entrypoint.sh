#!/bin/sh
# Container entry point: `cambox <command> --site $CAMBOX_SITE ...`.
#
# Before `run`, build the TensorRT engines for the input sizes in site.json
# if `detector.tensorrt` is on and they are missing (a few minutes on the
# first start of a box, instant afterwards; the engines live in the mounted
# models/ directory). A failed export is logged, not fatal: the detector
# falls back to the PyTorch model for any size without an engine.
set -eu

SITE="${CAMBOX_SITE:-configs/site.json}"
cmd="${1:-run}"
[ "$#" -gt 0 ] && shift

# Anything that is not a cambox command runs as is (`docker run cambox
# python ...`, a shell for a look inside).
case "$cmd" in
    check|run|replay|export|summary) ;;
    *) exec "$cmd" "$@" ;;
esac

if [ "$cmd" = "run" ]; then
    tensorrt=$(python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("detector", {}).get("tensorrt", False))' "$SITE")
    if [ "$tensorrt" = "True" ]; then
        echo "entrypoint: checking TensorRT engines for $SITE"
        cambox export --site "$SITE" \
            || echo "entrypoint: engine export failed, running with the PyTorch model" >&2
    fi
fi

exec cambox "$cmd" --site "$SITE" "$@"
