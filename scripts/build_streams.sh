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

# Camera "yard", long wait at the gate (brief, section 2). MEVA has no stay
# at the garage doors longer than about 80 s, so one is made from the yard
# footage: the clip is cut at 271.5 s, the 6 s window 265.5-271.5 s (the
# van stands alone, the niche door has closed behind the driver, the garage
# door starts to move only at 271.5 s) is repeated 30 times, then the clip
# continues.
# Nothing moves in that window, so the 3 min pause has no visible seam.
# Re-encoded once (libx264, crf 18)
# because cuts inside a GOP cannot be done with stream copy; ffmpeg is
# deterministic, so the file is the same on every machine.
src=data/streams/yard.mkv
out=data/streams/yard_wait.mkv
enc="-an -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p"
if [ -s "$out" ] && [ "$out" -nt "$src" ] && [ "$out" -nt "$0" ]; then
    echo "skip  $out (up to date)"
else
    echo "build $out"
    tmp=data/streams/.yard_wait
    mkdir -p "$tmp"
    # shellcheck disable=SC2086
    ffmpeg -hide_banner -loglevel error -nostdin -t 271.5 -i "$src" $enc -y "$tmp/a.mkv"
    # shellcheck disable=SC2086
    ffmpeg -hide_banner -loglevel error -nostdin -ss 265.5 -t 6 -i "$src" $enc -y "$tmp/b.mkv"
    # shellcheck disable=SC2086
    ffmpeg -hide_banner -loglevel error -nostdin -ss 271.5 -i "$src" $enc -y "$tmp/c.mkv"
    {
        echo "file 'a.mkv'"
        i=0
        while [ $i -lt 30 ]; do echo "file 'b.mkv'"; i=$((i + 1)); done
        echo "file 'c.mkv'"
    } > "$tmp/list.txt"
    ffmpeg -hide_banner -loglevel error -nostdin \
        -fflags +genpts -f concat -safe 0 -i "$tmp/list.txt" -c copy -y "$out"
    rm -r "$tmp"
fi

# Camera "yard", the van's arrival on a 40 s loop (210-250 s of the yard
# footage: 11 s of empty apron, then the van turns in and stops). Looped by
# the emulator it produces a fresh R1 every 40 s, which `tools/latency.py`
# uses to measure the time from an alert to its Telegram message. Not for
# acceptance: the seam is visible, that does not matter here.
out=data/streams/yard_burst.mkv
if [ -s "$out" ] && [ "$out" -nt "$src" ] && [ "$out" -nt "$0" ]; then
    echo "skip  $out (up to date)"
else
    echo "build $out"
    # shellcheck disable=SC2086
    ffmpeg -hide_banner -loglevel error -nostdin -ss 210 -t 40 -i "$src" $enc -y "$out"
fi

# Camera "counter" (brief, section 2): the Cafe dataset, place B, camera
# above the cash desk behind the barista (video 6), 43:30-51:20 of the
# recording: four queues in a row and, at the end, customers at the counter
# with a seated group right behind them. The dataset is published as JPEG
# frames at about 5 fps; data/samples/cafe_vid6.mp4 is those frames joined
# into one file (see scripts/get_samples.sh), so this stream runs at 5 fps
# too. Re-encoded because the cut points are inside a GOP.
src=data/samples/cafe_vid6.mp4
out=data/streams/counter.mkv
if [ ! -s "$src" ]; then
    echo "skip  $out ($src is missing, see scripts/get_samples.sh)"
elif [ -s "$out" ] && [ "$out" -nt "$src" ] && [ "$out" -nt "$0" ]; then
    echo "skip  $out (up to date)"
else
    echo "build $out"
    # shellcheck disable=SC2086
    ffmpeg -hide_banner -loglevel error -nostdin -ss 2610 -t 470 -i "$src" $enc -y "$out"
fi

# The waiting room under a second name, served on demand so that a live run
# sees the clip from 0:00 and reaches R7 at a known moment (demos).
ln -sf waiting.mkv data/streams/waiting_demo.mkv
