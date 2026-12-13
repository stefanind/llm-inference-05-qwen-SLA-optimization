# Cached decode profile

`Qwen/Qwen2.5-0.5B` on **Tesla T4**. Both models used the same 512-token WikiText-2 train prompt at batch size 1 and 24 cached decode steps.

PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 5.10.2.

| Measurement | FP16 (ms/token) | GPTQ cal128 (ms/token) | GPTQ - FP16 |
| --- | ---: | ---: | ---: |
| Unprofiled decode sample | 24.237 | 55.337 | +31.100 |
| GPU activity in trace | 8.352 | 43.753 | +35.400 |
| GPU gaps between activities in trace | 38.380 | 34.049 | -4.331 |
| Token embedding | 0.006 | 0.031 | +0.024 |
| Attention and KV cache | 21.464 | 19.428 | -2.036 |
| MLP total | 8.561 | 59.661 | +51.100 |
| MLP weight unpacking and dequantization | 0.000 | 30.385 | +30.385 |
| MLP matrix multiplies | 2.979 | 3.228 | +0.249 |
| Output head total | 2.669 | 7.925 | +5.255 |
| Output head weight dequantization | 0.000 | 5.235 | +5.235 |
| Output head matrix multiply | 1.335 | 1.345 | +0.010 |
| Token selection | 0.028 | 0.024 | -0.005 |

The unprofiled sample is a mean for one request. Component rows report summed CUDA time per step. Weight preparation and matrix multiplies are included in their component totals. GPU activity and gaps use the merged GPU timeline from its first to last activity. Use the regular 100-request benchmark for p95 and SLA checks.

Open the [FP16 trace](fp16.json) or the [128-window GPTQ trace](gptq-cal128.json).
