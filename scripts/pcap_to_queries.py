#!/usr/bin/env python3
"""Extracts IPv4 destination addresses from a pcap trace (CAIDA) into a binary
file of little-endian uint32, in packet order, to be used as the lookup workload.

CAIDA anonymized traces are link-level captures without an Ethernet header
(RAW / plain IPv4 linktype); this script handles both cases.

Usage:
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
                else:  # RAW / plain IPv4 (CAIDA traces default)
                    ip = dpkt.ip.IP(buf)
                if isinstance(ip, dpkt.ip.IP):
                    yield struct.unpack("!I", ip.dst)[0]
            except (dpkt.UnpackError, struct.error):
                continue


def synthetic(n, prefixes_path):
    """Generates random IPs inside the prefixes (useful before CAIDA access)."""
    nets = []
    with open(prefixes_path) as f:
        for line in f:
            cidr = line.split()[0]
            addr, ln = cidr.split("/")
            nets.append((struct.unpack("!I", socket.inet_aton(addr))[0], int(ln)))
    rnd = random.Random(42)
    for _ in tqdm(range(n), desc="synthetic"):
        base, ln = rnd.choice(nets)
        host_bits = 32 - ln
        yield base | (rnd.getrandbits(host_bits) if host_bits else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pcaps", nargs="*")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--limit", type=int, help="max packets per file")
    ap.add_argument("--synthetic", type=int, metavar="N")
    ap.add_argument("--prefixes")
    a = ap.parse_args()

    if a.synthetic:
        if not a.prefixes:
            sys.exit("--synthetic requires --prefixes")
        gen = synthetic(a.synthetic, a.prefixes)
    else:
        if not a.pcaps:
            sys.exit("give pcap files or --synthetic")
        gen = (ip for p in a.pcaps for ip in ips_from_pcap(p, a.limit))

    arr = np.fromiter(gen, dtype="<u4")
    arr.tofile(a.out)
    print(f"{arr.size} IPs written to {a.out} ({arr.nbytes / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
