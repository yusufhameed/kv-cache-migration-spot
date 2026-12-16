#!/usr/bin/env python3
"""netbench.py - parallel-connection and sustained-throughput test (stdlib only).

Question it answers: is ~5 Gbps (measured at midterm with ONE TCP stream) a
per-connection limit or the instance limit, and does the rate hold over minutes?

  recv  (standby node B):  python3 netbench.py recv
  send  (spot node A):     python3 netbench.py send --host <B-private-IP> --streams 4 --seconds 20

Each run opens N parallel TCP streams for S seconds. Throughput is the sum over
streams, sampled once per second from bytes the OS has accepted for sending
(accurate to within the socket buffer, a few MB, so fine for 1 s windows over
Gbps rates). Per-second rows go to --csv (appended).
"""
import argparse, os, socket, struct, threading, time

CHUNK = 1 << 20
HDR = struct.Struct("!Q")          # not used for sizes; kept for a 'ready' marker


def recv_conn(conn):
    with conn:
        try:
            while conn.recv(CHUNK):
                pass
            conn.sendall(b"K")
        except Exception:
            pass


def run_recv(port):
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port)); srv.listen(64)
    print(f"[recv] listening on :{port} (threaded)", flush=True)
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=recv_conn, args=(conn,), daemon=True).start()


def stream_worker(host, port, stop_at, counter, idx):
    buf = os.urandom(CHUNK)
    s = socket.create_connection((host, port), timeout=60)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    while time.perf_counter() < stop_at:
        s.sendall(buf)
        counter[idx] += CHUNK
    s.shutdown(socket.SHUT_WR)
    try:
        s.recv(1)
    except Exception:
        pass
    s.close()


def run_send(host, port, streams, seconds, csv_path, tag):
    counter = [0] * streams
    stop_at = time.perf_counter() + seconds
    ths = [threading.Thread(target=stream_worker, args=(host, port, stop_at, counter, i), daemon=True)
           for i in range(streams)]
    t0 = time.perf_counter()
    for t in ths: t.start()
    rows, last_b, last_t = [], 0, t0
    while any(t.is_alive() for t in ths):
        time.sleep(1.0)
        now = time.perf_counter(); b = sum(counter)
        gbps = (b - last_b) * 8 / (now - last_t) / 1e9
        rows.append((round(now - t0, 1), round(gbps, 3)))
        last_b, last_t = b, now
    total = sum(counter); dur = time.perf_counter() - t0
    avg = total * 8 / dur / 1e9
    steady = [g for (t, g) in rows if t > 5]           # drop the first 5 s (ramp / burst)
    steady_avg = sum(steady) / len(steady) if steady else float("nan")
    first5 = [g for (t, g) in rows if t <= 5]
    first5_avg = sum(first5) / len(first5) if first5 else float("nan")
    print(f"streams={streams} secs={seconds}: overall {avg:.2f} Gbps | first 5s {first5_avg:.2f} | after 5s {steady_avg:.2f}", flush=True)
    if csv_path:
        new = not os.path.exists(csv_path)
        with open(csv_path, "a") as f:
            if new: f.write("tag,streams,t_sec,gbps\n")
            for t, g in rows: f.write(f"{tag},{streams},{t},{g}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("recv"); r.add_argument("--port", type=int, default=9001)
    s = sub.add_parser("send")
    s.add_argument("--host", required=True); s.add_argument("--port", type=int, default=9001)
    s.add_argument("--streams", type=int, default=1); s.add_argument("--seconds", type=int, default=20)
    s.add_argument("--csv", default="netbench.csv"); s.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.mode == "recv": run_recv(a.port)
    else: run_send(a.host, a.port, a.streams, a.seconds, a.csv, a.tag or f"{a.streams}x{a.seconds}s")
