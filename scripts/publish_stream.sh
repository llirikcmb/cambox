#!/usr/bin/env sh
# Publish one emulated camera to MediaMTX. Called by MediaMTX itself from
# configs/mediamtx.yml (runOnInit / runOnDemand), which sets MTX_PATH to the
# path name and RTSP_PORT to its RTSP port. Reads data/streams/<MTX_PATH>.mkv
# at real-time speed, loops it forever and pushes it without re-encoding.
set -eu
exec ffmpeg -nostdin -hide_banner -loglevel warning \
    -re -stream_loop -1 -i "data/streams/$MTX_PATH.mkv" \
    -c copy -f rtsp -rtsp_transport tcp "rtsp://localhost:$RTSP_PORT/$MTX_PATH"
