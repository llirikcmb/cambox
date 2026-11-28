#!/usr/bin/env sh
# Build one loopable video file per emulated camera.
#
# For every configs/streams/<name>.txt (an ffmpeg concat list of MEVA clips)
# produce data/streams/<name>.mkv without re-encoding. The MEVA AVI files
# carry no presentation timestamps, which breaks `ffmpeg -stream_loop`
# (time resets to zero at the loop point and the concat demuxer cannot seek
# back), so the clips are remuxed once with generated timestamps and the
# RTSP emulator loops the resulting .mkv files instead.
set -eu

cd "$(dirname "$0")/.."
mkdir -p data/streams

for list in configs/streams/*.txt; do
    name=$(basename "$list" .txt)
    out="data/streams/$name.mkv"
    if [ -s "$out" ] && [ "$out" -nt "$list" ]; then
        echo "skip  $out (up to date)"
        continue
    fi
    echo "build $out"
    ffmpeg -hide_banner -loglevel error -nostdin \
        -fflags +genpts -f concat -safe 0 -i "$list" \
        -c copy -y "$out"
done
