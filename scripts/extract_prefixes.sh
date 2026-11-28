#!/usr/bin/env bash
# Converte um RIB MRT (RouteViews) em lista de prefixos IPv4 únicos:
#   "a.b.c.d/len ASN_de_origem"
# Uso: scripts/extract_prefixes.sh data/routeviews/rib.AAAAMMDD.HHMM.bz2 [saida]
set -euo pipefail

RIB=${1:?informe o arquivo rib.*.bz2}
OUT=${2:-"$(dirname "$0")/../data/processed/prefixes.txt"}
mkdir -p "$(dirname "$OUT")"

# bgpdump -m: TABLE_DUMP2|ts|B|peer_ip|peer_as|PREFIXO|AS_PATH|...
# Mantém só IPv4, pega o último AS do caminho como "next hop" sintético
# e deduplica por prefixo (o mesmo prefixo é visto por vários peers).
bgpdump -m "$RIB" 2>/dev/null \
  | awk -F'|' '$6 ~ /^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+\/[0-9]+$/ {
        n = split($7, path, " "); origin = path[n]; gsub(/[{}]/, "", origin);
        split(origin, o, ","); if (!($6 in seen)) { seen[$6] = 1; print $6, o[1] + 0 }
    }' \
  > "$OUT"

echo "Prefixos únicos: $(wc -l < "$OUT")  ->  $OUT"
echo "Distribuição por comprimento:"
awk '{ split($1, a, "/"); c[a[2]]++ } END { for (l = 0; l <= 32; l++) if (c[l]) printf "  /%-2d %8d\n", l, c[l] }' "$OUT"
