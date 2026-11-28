#!/usr/bin/env bash
# Converts a RouteViews MRT RIB into a list of unique IPv4 prefixes:
#   "a.b.c.d/len origin_ASN"
# Usage: scripts/extract_prefixes.sh data/routeviews/rib.YYYYMMDD.HHMM.bz2 [output]
set -euo pipefail

RIB=${1:?give the rib.*.bz2 file}
OUT=${2:-"$(dirname "$0")/../data/processed/prefixes.txt"}
mkdir -p "$(dirname "$OUT")"

# bgpdump -m: TABLE_DUMP2|ts|B|peer_ip|peer_as|PREFIX|AS_PATH|...
# Keeps IPv4 only, takes the last AS of the path as a synthetic "next hop"
# and deduplicates by prefix (the same prefix is seen by many peers).
bgpdump -m "$RIB" 2>/dev/null \
  | awk -F'|' '$6 ~ /^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+\/[0-9]+$/ {
        n = split($7, path, " "); origin = path[n]; gsub(/[{}]/, "", origin);
        split(origin, o, ","); if (!($6 in seen)) { seen[$6] = 1; print $6, o[1] + 0 }
    }' \
  > "$OUT"

echo "Unique prefixes: $(wc -l < "$OUT")  ->  $OUT"
echo "Distribution by prefix length:"
awk '{ split($1, a, "/"); c[a[2]]++ } END { for (l = 0; l <= 32; l++) if (c[l]) printf "  /%-2d %8d\n", l, c[l] }' "$OUT"
