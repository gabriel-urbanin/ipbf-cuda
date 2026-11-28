#!/usr/bin/env bash
# Downloads a RIB snapshot (full BGP table) from RouteViews.
# Usage: scripts/download_routeviews.sh [YYYY.MM] [YYYYMMDD] [HHMM] [collector]
#   e.g.: scripts/download_routeviews.sh 2026.11 20261101 0000
#   default collector: "" (route-views2, the main one). Others: route-views.sydney, route-views.linx ...
# File listing: https://archive.routeviews.org/bgpdata/
set -euo pipefail

YM=${1:-$(date -u +%Y.%m)}
YMD=${2:-$(date -u +%Y%m01)}
HM=${3:-0000}
COLLECTOR=${4:-}

BASE="https://archive.routeviews.org"
[ -n "$COLLECTOR" ] && BASE="$BASE/$COLLECTOR"
URL="$BASE/bgpdata/$YM/RIBS/rib.$YMD.$HM.bz2"

OUT_DIR="$(dirname "$0")/../data/routeviews"
mkdir -p "$OUT_DIR"
echo "Downloading $URL"
wget -c -O "$OUT_DIR/rib.$YMD.$HM.bz2" "$URL"
echo "Saved to $OUT_DIR/rib.$YMD.$HM.bz2"
