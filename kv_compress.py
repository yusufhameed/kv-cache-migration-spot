#!/usr/bin/env python3
"""kv_compress.py - does compressing a REAL KV cache help migration, and what does it cost in quality?

For several context lengths L and several text windows ("chunks") we:
  1. prefill the model on L real-English tokens (fp32 CPU run, or --device cuda --dtype float16),
  2. compress the KV cache with a scheme (fp16 / int8 / int4 / int4-kivi), keeping the actual packed bytes,
  3. decompress it, and teacher-force the next CONT real tokens using the decompressed cache,
  4. compare with the uncompressed cache: top-1 agreement, KL divergence of the next-token distribution, and the
     change in negative log-likelihood (NLL).

Schemes (sizes are measured from the packed tensors, scales included; ratio is relative to an fp16 cache):
  fp16        cast to half precision (the cache a real fp16 server would hold: ratio 1.0 by definition)
  int8        per-(token, head) absmax int8, fp16 scale
  int4        per-(token, head), groups of 32 channels, asymmetric min/max 4-bit, fp16 scale+zero
  int4-kivi   K: 4-bit, per-channel over groups of 32 tokens;  V: 4-bit per-token groups of 32 (KIVI-style layout)

Text: the GPL-3 licence text found on the machine (natural English, no download needed); windows do not overlap.
usage: python3 kv_compress.py --lengths 512 1024 2048 --chunks 5 --cont 64 --out results/compress.csv
"""
import argparse, csv, os, time, glob
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


# ---------------- quantizers: each returns (list_of_packed_tensors, dequant_fn) ----------------
def q_fp16(x):
    h = x.half()
    return [h], lambda p: p[0].float()


def q_int8(x):
    s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.round(x / s).clamp(-127, 127).to(torch.int8)
    return [q, s.half()], lambda p: p[0].float() * p[1].float()


def _pack4(q):                                   # q uint8 values 0..15, last dim even
    return q[..., 0::2] | (q[..., 1::2] << 4)


def _unpack4(p):
    return torch.stack([p & 0xF, p >> 4], dim=-1).reshape(*p.shape[:-1], p.shape[-1] * 2)


def q_int4(x, g=32):
    B, H, T, D = x.shape
    xg = x.reshape(B, H, T, D // g, g)
    mn, mx = xg.amin(-1, keepdim=True), xg.amax(-1, keepdim=True)
    sc = ((mx - mn) / 15.0).clamp(min=1e-8)
    q = torch.round((xg - mn) / sc).clamp(0, 15).to(torch.uint8)
    packed = _pack4(q)
    return [packed, sc.half(), mn.half()], lambda p: (_unpack4(p[0]).float() * p[1].float() + p[2].float()).reshape(B, H, T, D)


def q_int4_channel(x, g=32):                    # K: groups of g tokens, per channel
    B, H, T, D = x.shape
    assert T % g == 0 and D % 2 == 0
    xg = x.reshape(B, H, T // g, g, D)
    mn, mx = xg.amin(3, keepdim=True), xg.amax(3, keepdim=True)
    sc = ((mx - mn) / 15.0).clamp(min=1e-8)
    q = torch.round((xg - mn) / sc).clamp(0, 15).to(torch.uint8)
    packed = _pack4(q)                           # pack neighbouring channels
    return [packed, sc.half(), mn.half()], lambda p: (_unpack4(p[0]).float() * p[1].float() + p[2].float()).reshape(B, H, T, D)


SCHEMES = {
    "fp16": (q_fp16, q_fp16),
    "int8": (q_int8, q_int8),
    "int4": (q_int4, q_int4),
    "int4-kivi": (q_int4_channel, q_int4),       # (K quantizer, V quantizer)
}


def nbytes(ts):
    return sum(t.numel() * t.element_size() for t in ts)


def compress_cache(legacy, scheme):
    kq, vq = SCHEMES[scheme]
    packs, size = [], 0
    for k, v in legacy:
        pk, dk = kq(k); pv, dv = vq(v)
        packs.append((pk, dk, pv, dv)); size += nbytes(pk) + nbytes(pv)
    return packs, size


def decompress_cache(packs):
    return tuple((dk(pk), dv(pv)) for pk, dk, pv, dv in packs)


# ---------------- model / text ----------------
def load_text():
    files = sorted(glob.glob("/usr/share/common-licenses/*"))
    txt = "\n".join(open(f, errors="ignore").read() for f in files if os.path.isfile(f))
    return txt


@torch.no_grad()
def teacher_forced_logits(model, cache, cont_ids):
    """logits predicting cont[1:], computed by feeding cont[:-1] on top of `cache`."""
    out = model(input_ids=cont_ids[:, :-1], past_key_values=cache, use_cache=True)
    return out.logits[0].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048])
    ap.add_argument("--chunks", type=int, default=5); ap.add_argument("--cont", type=int, default=64)
    ap.add_argument("--model", default=MODEL); ap.add_argument("--out", default="results/compress.csv")
    ap.add_argument("--device", default="cpu"); ap.add_argument("--dtype", default="float32")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 1)
    dt = torch.float16 if a.dtype == "float16" else torch.float32
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dt).to(a.device).eval()
    ids_all = tok(load_text(), return_tensors="pt").input_ids[0]
    print("corpus tokens:", len(ids_all), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    rows, pos = [], 0
    fcsv = open(a.out, 'w', newline=''); wr = None
    for L in a.lengths:
        for c in range(a.chunks):
            win = ids_all[pos:pos + L + a.cont]; pos += L + a.cont
            if len(win) < L + a.cont: raise SystemExit("not enough text; lower --chunks or --lengths")
            ctx, cont = win[:L][None].to(a.device), win[L:][None].to(a.device)
            with torch.no_grad():
                t = time.perf_counter(); out = model(input_ids=ctx, past_key_values=DynamicCache(), use_cache=True, num_logits_to_keep=1); t_prefill = time.perf_counter() - t
            pkv = out.past_key_values; pkv = pkv.to_legacy_cache() if hasattr(pkv, 'to_legacy_cache') else pkv
            legacy = tuple((k.float().cpu(), v.float().cpu()) for k, v in pkv)
            base_cache = DynamicCache.from_legacy_cache(tuple((k.to(a.device, dt), v.to(a.device, dt)) for k, v in legacy))
            base_logits = teacher_forced_logits(model, base_cache, cont)
            tgt = cont[0, 1:]
            base_lp = torch.log_softmax(base_logits, -1)
            base_nll = float(-base_lp.gather(1, tgt[:, None]).mean())
            fp16_bytes = sum(k.numel() + v.numel() for k, v in legacy) * 2
            for scheme in SCHEMES:
                t = time.perf_counter(); packs, size = compress_cache(legacy, scheme); t_q = time.perf_counter() - t
                t = time.perf_counter(); deq = decompress_cache(packs); t_dq = time.perf_counter() - t
                cache = DynamicCache.from_legacy_cache(tuple((k.to(a.device, dt), v.to(a.device, dt)) for k, v in deq))
                lg = teacher_forced_logits(model, cache, cont); lp = torch.log_softmax(lg, -1)
                kl = float((base_lp.exp() * (base_lp - lp)).sum(-1).mean())
                nll = float(-lp.gather(1, tgt[:, None]).mean())
                row = dict(L=L, chunk=c, scheme=scheme, kv_bytes=size, fp16_bytes=fp16_bytes, ratio_vs_fp16=round(fp16_bytes / size, 3),
                           t_compress_s=round(t_q, 4), t_decompress_s=round(t_dq, 4), t_prefill_s=round(t_prefill, 3),
                           top1_agree=round(float((lg.argmax(-1) == base_logits.argmax(-1)).float().mean()), 4),
                           kl_nats=round(kl, 5), nll=round(nll, 4), base_nll=round(base_nll, 4), dnll=round(nll - base_nll, 4))
                rows.append(row); print(row, flush=True)
                if wr is None: wr = csv.DictWriter(fcsv, fieldnames=row.keys()); wr.writeheader()
                wr.writerow(row); fcsv.flush()
    fcsv.close(); print("wrote", a.out)


if __name__ == "__main__":
    main()
