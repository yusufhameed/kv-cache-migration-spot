#!/usr/bin/env python3
"""analyze_trace.py - trace-driven feasibility of KV-cache migration inside the 120 s spot warning.

Input: the public Azure LLM inference traces (Patel et al., "Splitwise", ISCA 2024):
  AzureLLMInferenceTrace_conv.csv / _code.csv, columns TIMESTAMP, ContextTokens, GeneratedTokens
  (traces/ directory; source: github.com/Azure/AzurePublicDataset).

The trace gives arrival times and token counts but NOT service times, so request lifetime is a MODEL:
    life = ContextTokens / PREFILL_TPS + GeneratedTokens / DECODE_TPS
and the KV cache of an in-flight request at time t holds ContextTokens + (tokens generated so far).
We treat the whole trace as the load of ONE server (an upper bound for a per-server load).

For each snapshot time we compute the total KV bytes that would have to move if the warning arrived then,
and the migration time at a given network rate R:  T = bytes / R   (network only; no GPU copy).

Also computed: the steady bandwidth that continuous replication of every new KV entry to a standby would need
(the 'preload / replicate' alternative) and the break-even prefill speed for migrate-vs-recompute.

usage: python3 analyze_trace.py [--bytes-per-token 131072] [--out-prefix results/trace]
"""
import argparse, json, os
import numpy as np, pandas as pd

BPT_DEFAULT = 131072            # Llama-3.1-8B fp16: 2*32 layers*8 kv heads*128 dim*2 B
RATES_GBPS = {"1 conn (4.96 Gbps)": 4.96, "8 conn (24.4 Gbps)": 24.4}
DEADLINE = 120.0


def load(path):
    d = pd.read_csv(path)
    d["t"] = (pd.to_datetime(d.TIMESTAMP) - pd.to_datetime(d.TIMESTAMP).min()).dt.total_seconds()
    return d.rename(columns={"ContextTokens": "ctx", "GeneratedTokens": "gen"})[["t", "ctx", "gen"]]


def inflight_kv_tokens(d, decode_tps, prefill_tps, step=5.0):
    """KV tokens held by in-flight requests at snapshot times (vectorised sweep)."""
    t0, ctx, gen = d.t.values, d.ctx.values, d.gen.values
    life = ctx / prefill_tps + gen / decode_tps
    t1 = t0 + life
    snaps = np.arange(0, d.t.max(), step)
    out = np.zeros(len(snaps)); nreq = np.zeros(len(snaps), dtype=int)
    order = np.argsort(t0); t0, t1, ctx, gen = t0[order], t1[order], ctx[order], gen[order]
    for i, s in enumerate(snaps):
        hi = np.searchsorted(t0, s, side="right")           # arrived by s
        lo_mask = t1[:hi] > s                               # still running
        a = t0[:hi][lo_mask]; c = ctx[:hi][lo_mask]; g = gen[:hi][lo_mask]
        done_gen = np.minimum(g, np.maximum(0.0, (s - a - c / prefill_tps)) * decode_tps)
        out[i] = (c + done_gen).sum(); nreq[i] = lo_mask.sum()
    return snaps, out, nreq


def summarize(name, d, bpt, decode_tps, prefill_tps):
    snaps, toks, nreq = inflight_kv_tokens(d, decode_tps, prefill_tps)
    b = toks * bpt
    row = dict(trace=name, decode_tps=decode_tps, requests=len(d), duration_s=float(d.t.max()),
               req_per_s=len(d) / float(d.t.max()),
               ctx_p50=float(np.percentile(d.ctx, 50)), ctx_p90=float(np.percentile(d.ctx, 90)),
               ctx_p99=float(np.percentile(d.ctx, 99)), ctx_max=int(d.ctx.max()),
               gen_p50=float(np.percentile(d.gen, 50)), gen_p90=float(np.percentile(d.gen, 90)),
               inflight_p50=float(np.percentile(nreq, 50)), inflight_p99=float(np.percentile(nreq, 99)),
               kv_gib_p50=float(np.percentile(b, 50) / 2**30), kv_gib_p99=float(np.percentile(b, 99) / 2**30),
               kv_gib_max=float(b.max() / 2**30))
    for lbl, g in RATES_GBPS.items():
        T = b * 8 / (g * 1e9)
        row[f"T_p50_s[{lbl}]"] = float(np.percentile(T, 50)); row[f"T_p99_s[{lbl}]"] = float(np.percentile(T, 99))
        row[f"T_max_s[{lbl}]"] = float(T.max()); row[f"frac_meet_120s[{lbl}]"] = float((T < DEADLINE).mean())
    # replication alternative: every token's KV (context once + generated) must be copied as it is created
    total_tokens = float((d.ctx + d.gen).sum())
    avg_bytes_per_s = total_tokens * bpt / float(d.t.max())
    per_min = (d.assign(m=(d.t // 60).astype(int)).groupby("m").apply(lambda x: (x.ctx + x.gen).sum()) * bpt / 60.0)
    row["replicate_avg_gbps"] = avg_bytes_per_s * 8 / 1e9
    row["replicate_peak_min_gbps"] = float(per_min.max() * 8 / 1e9)
    row["replicate_TiB_per_30d"] = avg_bytes_per_s * 30 * 86400 / 2**40
    return row, snaps, b


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="traces"); ap.add_argument("--bytes-per-token", type=int, default=BPT_DEFAULT)
    ap.add_argument("--prefill-tps", type=float, default=10000.0); ap.add_argument("--out-prefix", default="results/trace")
    a = ap.parse_args(); os.makedirs(os.path.dirname(a.out_prefix) or ".", exist_ok=True)
    rows, series = [], {}
    for name in ["conv", "code"]:
        d = load(os.path.join(a.traces, f"AzureLLMInferenceTrace_{name}.csv"))
        for tps in (20.0, 40.0, 80.0):
            r, snaps, b = summarize(name, d, a.bytes_per_token, tps, a.prefill_tps); rows.append(r)
            if tps == 40.0: series[name] = (snaps, b)
    df = pd.DataFrame(rows); df.to_csv(a.out_prefix + "_summary.csv", index=False)
    np.savez(a.out_prefix + "_series.npz", **{f"{k}_t": v[0] for k, v in series.items()}, **{f"{k}_b": v[1] for k, v in series.items()})
    pd.set_option("display.width", 250, "display.max_columns", 50)
    print(df.T.to_string())
    print("\nbreak-even prefill speed P* = R / bytes_per_token (migration wins if the standby's prefill is slower):")
    for lbl, g in RATES_GBPS.items():
        print(f"  {lbl}: P* = {g*1e9/8/a.bytes_per_token:,.0f} tokens/s")
