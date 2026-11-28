#!/usr/bin/env sh
# Download a pinned MediaMTX release into .tools/mediamtx/ and verify its
# checksum. MediaMTX (MIT) is the RTSP server that emulates the site cameras
# during development; it is not part of the cambox product.
set -eu

VERSION="${MEDIAMTX_VERSION:-v1.21.4}"
ARCH="${MEDIAMTX_ARCH:-linux_amd64}"
DEST="$(dirname "$0")/../.tools/mediamtx"
BASE="https://github.com/bluenviron/mediamtx/releases/download/$VERSION"
TARBALL="mediamtx_${VERSION}_${ARCH}.tar.gz"

if [ -x "$DEST/mediamtx" ] && [ "$("$DEST/mediamtx" --version 2>/dev/null)" = "$VERSION" ]; then
    echo "mediamtx $VERSION already in $DEST"
    exit 0
fi

mkdir -p "$DEST"
cd "$DEST"
echo "downloading $TARBALL"
curl -sSfL -o "$TARBALL" "$BASE/$TARBALL"
curl -sSfL -o checksums.sha256 "$BASE/checksums.sha256"
grep " \*\{0,1\}$TARBALL\$" checksums.sha256 | sed 's/\*//' | sha256sum -c -
tar xzf "$TARBALL" mediamtx LICENSE
rm -f "$TARBALL" checksums.sha256
echo "mediamtx $("./mediamtx" --version) installed in $DEST"
