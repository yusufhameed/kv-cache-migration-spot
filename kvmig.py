#!/usr/bin/env python3
"""kvmig.py - KV-cache migration transfer harness for "Racing the Clock" (CS2430).

Stdlib only. Moves a synthetic buffer shaped like a Llama-3.1-8B fp16 KV cache
(131072 bytes/token = 2 (K,V) * 32 layers * 8 KV heads * 128 head_dim * 2 bytes)
from a "spot" node to a "standby" node over TCP, and times it against the
120-second spot-interruption deadline.

Modes
  recv   run on the standby node: accept transfers and acknowledge them
  bench  run on the spot node: sweep context lengths x bandwidth caps, write CSV
  watch  run on the spot node: poll EC2 metadata for the real spot interruption
         notice (or --simulate-after N seconds) and migrate when it fires

The bytes sent are random-looking filler: for an UNcompressed transfer only the
size matters. Compression experiments need real KV tensors and are NOT done here.
"""
import argparse, csv, os, socket, struct, sys, time, urllib.request

BYTES_PER_TOKEN = 2 * 32 * 8 * 128 * 2      # 131072
DEADLINE_S = 120.0
CHUNK = 1 << 20                              # 1 MiB
HDR = struct.Struct("!Q")


def recv_exact(conn, n):
    got = 0
    while got < n:
        b = conn.recv(min(CHUNK, n - got))
        if not b:
            raise ConnectionError("peer closed early")
        got += len(b)


def run_recv(port):
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(4)
    print(f"[recv] listening on :{port}", flush=True)
    while True:
        conn, addr = srv.accept()
        with conn:
            try:
                (total,) = HDR.unpack(conn.recv(HDR.size, socket.MSG_WAITALL))
                recv_exact(conn, total)
                conn.sendall(b"K")
                print(f"[recv] {total/2**20:.0f} MiB from {addr[0]}", flush=True)
            except Exception as e:
                print(f"[recv] error: {e}", flush=True)


def send_cache(host, port, nbytes, cap_gbps=None):
    """Send nbytes, return seconds until the receiver acknowledges (0 = no cap)."""
    buf = os.urandom(CHUNK)
    t0 = time.perf_counter()
    s = socket.create_connection((host, port), timeout=600)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.sendall(HDR.pack(nbytes))
    sent = 0
    cap_Bps = cap_gbps * 1e9 / 8 if cap_gbps else None
    while sent < nbytes:
        n = min(CHUNK, nbytes - sent)
        s.sendall(buf if n == CHUNK else buf[:n])
        sent += n
        if cap_Bps:                           # pace to emulate a bandwidth cap
            ahead = sent / cap_Bps - (time.perf_counter() - t0)
            if ahead > 0:
                time.sleep(ahead)
    assert s.recv(1) == b"K"
    dt = time.perf_counter() - t0
    s.close()
    return dt


def run_bench(host, port, out, trials, probe_mib, caps):
    rows = []
    for cap in caps:
        # fixed probe size per cap -> measured throughput; keep slow caps short
        probe = probe_mib if (cap is None or cap >= 5) else max(128, probe_mib // 4)
        for t in range(trials):
            nbytes = probe * 2**20
            dt = send_cache(host, port, nbytes, cap)
            gbps = nbytes * 8 / dt / 1e9
            rows.append(dict(cap_gbps=cap or 0, probe_mib=probe, trial=t,
                             seconds=round(dt, 4), gbps=round(gbps, 4)))
            print(f"cap={cap or 'none'} Gbps probe={probe}MiB trial={t} "
                  f"{dt:.2f}s {gbps:.2f} Gbps", flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out}")


def spot_notice_present():
    """True if EC2 IMDSv2 reports a spot interruption (instance-action) notice."""
    try:
        req = urllib.request.Request("http://169.254.169.254/latest/api/token",
                                     method="PUT",
                                     headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"})
        tok = urllib.request.urlopen(req, timeout=1).read().decode()
        req = urllib.request.Request("http://169.254.169.254/latest/meta-data/spot/instance-action",
                                     headers={"X-aws-ec2-metadata-token": tok})
        urllib.request.urlopen(req, timeout=1)
        return True
    except Exception:
        return False


def run_watch(host, port, tokens, cap, simulate_after):
    nbytes = tokens * BYTES_PER_TOKEN
    start = time.time()
    print(f"[watch] armed; will migrate {tokens} tokens ({nbytes/2**30:.2f} GiB)", flush=True)
    while True:
        fired = (simulate_after is not None and time.time() - start >= simulate_after) \
            or (simulate_after is None and spot_notice_present())
        if fired:
            break
        time.sleep(1.0 if simulate_after is None else 0.1)
    print("[watch] interruption warning received -> migrating", flush=True)
    dt = send_cache(host, port, nbytes, cap)
    ok = dt <= DEADLINE_S
    print(f"[watch] done in {dt:.2f}s -> {'MET' if ok else 'MISSED'} the {DEADLINE_S:.0f}s deadline")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("recv"); r.add_argument("--port", type=int, default=9000)
    b = sub.add_parser("bench")
    b.add_argument("--host", required=True); b.add_argument("--port", type=int, default=9000)
    b.add_argument("--out", default="results.csv"); b.add_argument("--trials", type=int, default=3)
    b.add_argument("--probe-mib", type=int, default=2048)
    b.add_argument("--caps", type=float, nargs="*", default=[0, 10, 5, 2, 1],
                   help="Gbps caps to emulate; 0 = uncapped")
    w = sub.add_parser("watch")
    w.add_argument("--host", required=True); w.add_argument("--port", type=int, default=9000)
    w.add_argument("--tokens", type=int, default=32768)
    w.add_argument("--cap", type=float, default=None)
    w.add_argument("--simulate-after", type=float, default=None,
                   help="fire a simulated warning after N seconds instead of polling IMDS")
    a = ap.parse_args()
    if a.mode == "recv":
        run_recv(a.port)
    elif a.mode == "bench":
        run_bench(a.host, a.port, a.out, a.trials, a.probe_mib, [c or None for c in a.caps])
    else:
        run_watch(a.host, a.port, a.tokens, a.cap, a.simulate_after)
