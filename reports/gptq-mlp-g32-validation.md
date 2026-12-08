# Qwen quantization benchmark

`Qwen/Qwen2.5-0.5B` on **Tesla T4** with variant `gptq-mlp-g32`.

**Candidate SLA FAIL.**

| Metric                             | Measured             | Candidate target       | Result |
| ---------------------------------- | -------------------- | ---------------------- | ------ |
| GPU-resident weights               | 382.58 MiB           | <= 384.00 MiB          | PASS   |
| Peak CUDA allocation               | 660.98 MiB           | -                      | -      |
| Perplexity                         | 18.973 (1.053x FP16) | <= 18.919 (1.05x FP16) | FAIL   |
| Median run p95 time to first token | 68.62 ms             | <= 300 ms              | PASS   |
| Median run p95 decode time         | 48.93 ms/token       | <= 30 ms/token         | FAIL   |
| Completed requests                 | 300 / 300            | 300 / 300              | PASS   |

- **Workload** Batch size 1, 512 input tokens, 128 generated tokens, 5 warm-up requests.
- **Quality evaluation** wikitext-2-raw-v1 `validation` split, 261,698 scored tokens.
- **Runtime** PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 5.10.2.

## Latency runs

Each run has 5 warm-ups and 100 timed requests.

| Run | p95 TTFT | p95 decode     | Completed | SLA  |
| --- | -------- | -------------- | --------- | ---- |
| 1   | 68.29 ms | 48.95 ms/token | 100 / 100 | FAIL |
| 2   | 68.62 ms | 48.90 ms/token | 100 / 100 | FAIL |
| 3   | 69.13 ms | 48.93 ms/token | 100 / 100 | FAIL |

- **Run p95 TTFT range** 68.29 to 69.13 ms.
- **Run p95 decode range** 48.90 to 48.95 ms/token.
