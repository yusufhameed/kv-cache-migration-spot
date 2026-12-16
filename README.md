# Racing the Clock: KV-cache migration for spot-instance LLM serving

COMPSCI 2430 final project (Yusuf Hameed, solo). Question: can the KV cache of an LLM server move to a
standby GPU inside AWS's two-minute spot warning, and does compression help?

## Layout
| file | what it does |
|---|---|
| `netbench.py` | TCP goodput between two EC2 instances, 1..N parallel streams, sustained runs (stdlib only) |
| `kvmig.py` | midterm migration tool: synthetic KV buffer streaming, rate caps, probe (stdlib + optional torch) |
| `kv_roundtrip.py` | real-model test: prefill on A, serialize, send over TCP, restore on B, compare to re-prefill on B and check greedy output matches. `--device cpu|cuda`, `--dtype`, `--model` |
| `kv_compress.py` | KV quantization schemes (fp16, int8, int4 per token, int4 KIVI-style) with size, speed and quality (top-1 agreement, KL, delta-NLL) |
| `analyze_trace.py` | replays the Azure LLM inference traces: in-flight KV, migration time, replication bandwidth, break-even prefill speed |
| `results/` | raw CSVs used in the report |

## Reproduce
```bash
pip install numpy pandas matplotlib
# 1) trace analysis (no GPU needed)
mkdir -p traces && cd traces
curl -LO https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv
curl -LO https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_code.csv
cd .. && python3 analyze_trace.py 

# 2) two EC2 machines in the same AZ (we used c5n.large, Ubuntu); B = standby, A = spot
#    network:   B: python3 netbench.py recv           A: python3 netbench.py send --host <B-private-IP> --streams 8 --seconds 20
#    migration: pip install torch transformers
#               B: python3 kv_roundtrip.py serve --port 9002
#               A: python3 kv_roundtrip.py client --host <B-private-IP> --lengths 256 512 1024 2048 --trial 1 --out rt1.csv
#    GPU:       add --device cuda --dtype float16

# 3) compression quality (one machine)
python3 kv_compress.py --lengths 512 1024 2048 --chunks 5 --cont 64 --out results/compress.csv
```

## Scope
CPU model measurements, modeled request lifetimes in the trace analysis,
Qwen2.5-0.5B for end-to-end checks. See the report for details.
