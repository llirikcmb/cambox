#!/usr/bin/env sh
# Download the MEVA clips the stand is built on into data/samples/.
#
# MEVA (https://mevadata.org, CC BY 4.0) publishes its footage in a public
# S3 bucket; the seven 5-minute clips referenced by configs/streams/*.txt
# are about 1 GB together. Files that are already there with the full size
# are skipped, a partial download is resumed.
set -eu

cd "$(dirname "$0")/.."
DEST="${SAMPLES_DIR:-data/samples}"
BASE="https://mevadata-public-01.s3.amazonaws.com/drops-123-r13"
mkdir -p "$DEST"

# Every clip named in the stream lists, once.
clips=$(grep -h "^file " configs/streams/*.txt | sed "s|.*/||; s|'||g" | sort -u)
for clip in $clips; do
    # 2018-03-05.10-25-00.10-30-00.hospital.G301.r13.avi -> 2018-03-05/10/
    day=${clip%%.*}
    hour=$(echo "$clip" | cut -d. -f2 | cut -d- -f1)
    url="$BASE/$day/$hour/$clip"
    out="$DEST/$clip"
    size=$(curl -sSfI "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:" {print $2}')
    if [ -f "$out" ] && [ "$(stat -c %s "$out")" = "$size" ]; then
        echo "skip  $out"
        continue
    fi
    echo "get   $clip ($((size / 1048576)) MB)"
    curl -sSfL -C - -o "$out" "$url"
done
echo "samples in $DEST"

# Camera "counter" comes from another dataset: Cafe (POSTECH, Kim et al.,
# ECCV 2024, https://dk-kim.github.io/CAFE), video 6, the camera above the
# cash desk. It is published as a 133 GB archive of JPEG frames, not as
# clips, so it is not fetched here: the frames of video 6 were joined into
# $DEST/cafe_vid6.mp4 (1080p, 5 fps, 58 min, 2.2 GB) once and the file is
# kept outside the repository. Licence terms are being clarified with the
# authors (docs/requirements.md, section 2).
if [ ! -s "$DEST/cafe_vid6.mp4" ]; then
    echo "note  $DEST/cafe_vid6.mp4 (camera counter) is not here, see the comment at the end of $0"
fi
