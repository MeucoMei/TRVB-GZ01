#!/bin/sh
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/.." && pwd)
OUT="$ROOT/TRVB_GZ_04_Final_Audit.zip"
cat "$HERE"/archive_parts/*/part-*.bin > "$OUT"
(cd "$ROOT" && sha256sum -c TRVB_GZ_04/Final_Audit.zip.sha256)
unzip -t "$OUT"
