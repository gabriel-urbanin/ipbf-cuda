#!/usr/bin/env python3
"""Extrai os IPs de destino IPv4 de um trace pcap (CAIDA) para um arquivo binário
de uint32 (little-endian), na ordem dos pacotes, para usar como carga de busca.

Os traces CAIDA "anonymized" são capturas de enlace sem cabeçalho Ethernet
(linktype RAW / IPv4 direto); este script trata os dois casos.

Uso:
    python scripts/pcap_to_queries.py data/caida/equinix-*.pcap.gz -o data/processed/queries.bin
    python scripts/pcap_to_queries.py --synthetic 10000000 --prefixes data/processed/prefixes.txt -o data/processed/queries.bin
"""
import argparse
import gzip
import random
import socket
import struct
import sys

import dpkt
import numpy as np
from tqdm import tqdm


def open_maybe_gz(path):
    return gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")


def ips_from_pcap(path, limit=None):
    with open_maybe_gz(path) as fh:
        try:
            reader = dpkt.pcap.Reader(fh)
        except ValueError:
            fh.seek(0)
            reader = dpkt.pcapng.Reader(fh)
        dlt = reader.datalink()
        for i, (_, buf) in enumerate(tqdm(reader, desc=path, unit="pkt")):
            if limit and i >= limit:
                break
            try:
                if dlt == dpkt.pcap.DLT_EN10MB:
                    ip = dpkt.ethernet.Ethernet(buf).data
                else:  # RAW / IPv4 direto (padrão dos traces CAIDA)
                    ip = dpkt.ip.IP(buf)
                if isinstance(ip, dpkt.ip.IP):
                    yield struct.unpack("!I", ip.dst)[0]
            except (dpkt.UnpackError, struct.error):
                continue


def synthetic(n, prefixes_path):
    """Gera IPs aleatórios dentro dos prefixos (útil antes de ter acesso ao CAIDA)."""
    nets = []
    with open(prefixes_path) as f:
        for line in f:
            cidr = line.split()[0]
            addr, ln = cidr.split("/")
            nets.append((struct.unpack("!I", socket.inet_aton(addr))[0], int(ln)))
    rnd = random.Random(42)
    for _ in tqdm(range(n), desc="sintético"):
        base, ln = rnd.choice(nets)
        host_bits = 32 - ln
        yield base | (rnd.getrandbits(host_bits) if host_bits else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pcaps", nargs="*")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--limit", type=int, help="máximo de pacotes por arquivo")
    ap.add_argument("--synthetic", type=int, metavar="N")
    ap.add_argument("--prefixes")
    a = ap.parse_args()

    if a.synthetic:
        if not a.prefixes:
            sys.exit("--synthetic requer --prefixes")
        gen = synthetic(a.synthetic, a.prefixes)
    else:
        if not a.pcaps:
            sys.exit("informe arquivos pcap ou --synthetic")
        gen = (ip for p in a.pcaps for ip in ips_from_pcap(p, a.limit))

    arr = np.fromiter(gen, dtype="<u4")
    arr.tofile(a.out)
    print(f"{arr.size} IPs gravados em {a.out} ({arr.nbytes / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
