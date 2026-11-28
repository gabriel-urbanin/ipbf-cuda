#!/usr/bin/env bash
# Baixa um snapshot RIB (tabela BGP completa) do RouteViews.
# Uso: scripts/download_routeviews.sh [AAAA.MM] [AAAAMMDD] [HHMM] [coletor]
#   ex.: scripts/download_routeviews.sh 2026.11 20261101 0000
#   coletor padrão: "" (route-views2, o principal). Outros: route-views.sydney, route-views.linx ...
# Lista de arquivos: https://archive.routeviews.org/bgpdata/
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
echo "Baixando $URL"
wget -c -O "$OUT_DIR/rib.$YMD.$HM.bz2" "$URL"
echo "Salvo em $OUT_DIR/rib.$YMD.$HM.bz2"
