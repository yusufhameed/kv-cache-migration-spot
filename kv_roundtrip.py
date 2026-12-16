#!/usr/bin/env python3
"""kv_roundtrip.py - migrate a REAL KV cache of a small model between two machines (CPU).

For each context length L it measures, and checks:
  MIGRATE   A runs the prompt (prefill), serializes the KV cache, sends it to B; B
            rebuilds the cache and continues generating K tokens.
  RECOMPUTE B gets only the prompt ids and runs the prefill itself, then generates K tokens.
  CHECK     both of B's continuations must equal what A would have generated itself.

Default model: Qwen2.5-0.5B-Instruct (fp32, CPU). Numbers are CPU numbers: on a GPU the prefill is
much faster, so the migrate-vs-recompute comparison does NOT carry over to GPUs.
GPU run:  add  --device cuda --dtype float16 [--model Qwen/Qwen2.5-1.5B-Instruct]  to BOTH commands.
The GPU->host copy (t_d2h) and host->GPU copy (t_h2d) are timed separately in that case.

  B:  python3 kv_roundtrip.py serve --port 9002
  A:  python3 kv_roundtrip.py client --host <B-private-IP> --port 9002 --lengths 256 512 1024 2048
Local self-test with a tiny random model (no download):  add --tiny to BOTH commands.
"""
import argparse, csv, json, os, socket, struct, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, Qwen2Config

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEV = "cpu"; DT = torch.float32; NPDT = np.float32
H = struct.Struct("!QQ")      # (json length, payload length)


# ---------- model ----------
def sync():
    if DEV == "cuda": torch.cuda.synchronize()


def load_model(tiny, model_name=None):
    torch.set_num_threads(os.cpu_count() or 1)
    if tiny:
        torch.manual_seed(0)
        cfg = Qwen2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=2, vocab_size=1000, max_position_embeddings=8192)
        m = AutoModelForCausalLM.from_config(cfg, torch_dtype=DT)
        tok = None
    else:
        m = AutoModelForCausalLM.from_pretrained(model_name or MODEL, torch_dtype=DT)
        tok = AutoTokenizer.from_pretrained(model_name or MODEL)
    return m.to(DEV).eval(), tok


@torch.no_grad()
def prefill(model, ids):
    out = model(input_ids=ids.to(DEV), past_key_values=DynamicCache(), use_cache=True, num_logits_to_keep=1)
    sync()
    return out.past_key_values, int(out.logits[0, -1].argmax())


@torch.no_grad()
def decode(model, cache, tok0, K):
    toks, cur = [tok0], tok0
    for _ in range(K - 1):
        o = model(input_ids=torch.tensor([[cur]], device=DEV), past_key_values=cache, use_cache=True)
        cache = o.past_key_values
        cur = int(o.logits[0, -1].argmax())
        toks.append(cur)
    return toks


# ---------- KV (de)serialization ----------
def kv_to_bytes(cache):
    """returns meta, payload, seconds spent copying device->host (0 on CPU)"""
    legacy = cache.to_legacy_cache() if hasattr(cache, 'to_legacy_cache') else cache
    tensors = []
    for k, v in legacy:
        tensors += [k.contiguous(), v.contiguous()]
    sync(); t = time.perf_counter()
    host = [x.cpu() for x in tensors]; sync(); t_d2h = time.perf_counter() - t if DEV == "cuda" else 0.0
    meta = {"shapes": [list(x.shape) for x in host], "dtype": str(NPDT.__name__)}
    return meta, b"".join(x.numpy().tobytes() for x in host), t_d2h


def bytes_to_kv(meta, payload):
    arrs, off = [], 0
    for shp in meta["shapes"]:
        n = int(np.prod(shp))
        a = np.frombuffer(payload, dtype=NPDT, count=n, offset=off).reshape(shp).copy()
        arrs.append(torch.from_numpy(a)); off += n * a.itemsize
    t = time.perf_counter(); arrs = [x.to(DEV) for x in arrs]; sync(); t_h2d = time.perf_counter() - t if DEV == "cuda" else 0.0
    return DynamicCache.from_legacy_cache(tuple(zip(arrs[0::2], arrs[1::2]))), t_h2d


# ---------- framing ----------
def send_msg(s, obj, payload=b""):
    j = json.dumps(obj).encode()
    s.sendall(H.pack(len(j), len(payload))); s.sendall(j)
    if payload: s.sendall(payload)


def recv_exact(s, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = s.recv(min(1 << 20, n - len(buf)))
        if not chunk: raise ConnectionError("peer closed")
        buf += chunk
    return bytes(buf)


def recv_msg(s):
    jl, pl = H.unpack(recv_exact(s, H.size))
    return json.loads(recv_exact(s, jl)), (recv_exact(s, pl) if pl else b"")


# ---------- server (standby node B) ----------
def serve(port, tiny, model_name=None):
    model, _ = load_model(tiny, model_name)
    c, t0 = prefill(model, torch.randint(0, 900, (1, 32))); decode(model, c, t0, 4)   # warm-up
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port)); srv.listen(2)
    print(f"[serve] model ready, listening on :{port}", flush=True)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[serve] connection from {addr[0]}", flush=True)
        with conn:
            try:
                while True:
                    req, payload = recv_msg(conn)
                    K = req["K"]
                    if req["mode"] == "migrate":
                        t = time.perf_counter(); cache, t_h2d = bytes_to_kv(req["meta"], payload)
                        t_restore = time.perf_counter() - t
                        t = time.perf_counter(); toks = decode(model, cache, req["tok0"], K)
                        send_msg(conn, {"toks": toks, "t_restore": t_restore, "t_h2d": t_h2d, "t_decode": time.perf_counter() - t})
                    else:
                        ids = torch.tensor([req["ids"]])
                        t = time.perf_counter(); cache, tok0 = prefill(model, ids); t_pre = time.perf_counter() - t
                        t = time.perf_counter(); toks = decode(model, cache, tok0, K)
                        send_msg(conn, {"toks": toks, "t_prefill": t_pre, "t_decode": time.perf_counter() - t})
            except ConnectionError:
                print("[serve] client done", flush=True)


# ---------- client (spot node A) ----------
PASSAGE = ("Cloud providers rent spare GPU capacity at a steep discount, but they can take a machine back "
           "with only two minutes of warning. A language model server keeps a key value cache for every "
           "conversation it is serving, and losing that cache means the conversation must be recomputed. ")


def make_ids(L, tok):
    if tok is None:
        g = torch.Generator().manual_seed(L); return torch.randint(0, 900, (1, L), generator=g)
    text = PASSAGE * (L // 20 + 2)
    ids = tok(text, return_tensors="pt").input_ids
    while ids.shape[1] < L:
        text += PASSAGE; ids = tok(text, return_tensors="pt").input_ids
    return ids[:, :L]


def client(host, port, lengths, K, out, tiny, model_name=None, trial=0):
    model, tok = load_model(tiny, model_name)
    c, t0 = prefill(model, make_ids(32, tok)); decode(model, c, t0, 4)               # warm-up
    s = socket.create_connection((host, port), timeout=1800)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    rows = []
    for L in lengths:
        ids = make_ids(L, tok)
        t = time.perf_counter(); cache, tok0 = prefill(model, ids); t_prefill_A = time.perf_counter() - t
        t = time.perf_counter(); meta, payload, t_d2h = kv_to_bytes(cache); t_ser = time.perf_counter() - t
        t = time.perf_counter()
        send_msg(s, {"mode": "migrate", "K": K, "tok0": tok0, "meta": meta}, payload)
        r1, _ = recv_msg(s); wall = time.perf_counter() - t
        t_transfer = max(wall - r1["t_restore"] - r1["t_decode"], 1e-9)
        migrate_total = t_ser + wall - r1["t_decode"]
        ref = decode(model, cache, tok0, K)                                         # what A itself would generate
        send_msg(s, {"mode": "recompute", "K": K, "ids": ids[0].tolist()}); r2, _ = recv_msg(s)
        row = dict(trial=trial, device=DEV, dtype=str(DT).split(".")[-1], L=L, kv_bytes=len(payload), bytes_per_token=len(payload) // L,
                   t_prefill_A=round(t_prefill_A, 3), t_serialize=round(t_ser, 4), t_transfer=round(t_transfer, 4),
                   t_d2h=round(t_d2h, 4), t_h2d=round(r1.get("t_h2d", 0.0), 4), t_restore=round(r1["t_restore"], 4), migrate_total=round(migrate_total, 4),
                   recompute_B=round(r2["t_prefill"], 3), prefill_tok_per_s=round(L / r2["t_prefill"], 1), transfer_gbps=round(len(payload) * 8 / t_transfer / 1e9, 3),
                   match_migrate=int(r1["toks"] == ref), match_recompute=int(r2["toks"] == ref))
        rows.append(row); print(row, flush=True)
        if tok is not None and L == lengths[0]:
            print("A's own continuation:", repr(tok.decode(ref)), "\nB after MIGRATE   :", repr(tok.decode(r1["toks"])), flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print("wrote", out)
    print("\nL | KV MiB | serialize+transfer+restore (s) | recompute on B (s) | outputs identical (migrate/recompute)")
    for r in rows:
        print(f"{r['L']} | {r['kv_bytes']/2**20:.1f} | {r['migrate_total']:.2f} | {r['recompute_B']:.2f} | {r['match_migrate']}/{r['match_recompute']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="mode", required=True)
    sv = sub.add_parser("serve"); sv.add_argument("--port", type=int, default=9002); sv.add_argument("--tiny", action="store_true")
    cl = sub.add_parser("client"); cl.add_argument("--host", required=True); cl.add_argument("--port", type=int, default=9002)
    cl.add_argument("--lengths", type=int, nargs="+", default=[256, 512, 1024, 2048]); cl.add_argument("--k", type=int, default=16)
    cl.add_argument("--out", default="kv_results.csv"); cl.add_argument("--tiny", action="store_true")
    cl.add_argument("--trial", type=int, default=0, help="trial index recorded in the csv")
    for p in (sv, cl):
        p.add_argument("--model", default=None); p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
        p.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    a = ap.parse_args()
    DEV = a.device; DT = torch.float16 if a.dtype == "float16" else torch.float32; NPDT = np.float16 if a.dtype == "float16" else np.float32
    if a.mode == "serve": serve(a.port, a.tiny, a.model)
    else: client(a.host, a.port, a.lengths, a.k, a.out, a.tiny, a.model, a.trial)
