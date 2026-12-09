# Qwen quantization benchmark

`Qwen/Qwen2.5-0.5B` on **Tesla T4** with variant `gptq_mixed:load_group32_c4`.

**Candidate SLA FAIL.**

| Metric                  | Measured             | Candidate target       | Result |
| ----------------------- | -------------------- | ---------------------- | ------ |
| GPU-resident weights    | 382.58 MiB           | <= 384.00 MiB          | PASS   |
| Peak CUDA allocation    | 685.53 MiB           | -                      | -      |
| Perplexity              | 19.162 (1.064x FP16) | <= 18.919 (1.05x FP16) | FAIL   |
| p95 time to first token | 72.43 ms             | <= 300 ms              | PASS   |
| p95 decode time         | 51.29 ms/token       | <= 30 ms/token         | FAIL   |
| Completed requests      | 100 / 100            | 100 / 100              | PASS   |

- **Workload** Batch size 1, 512 input tokens, 128 generated tokens, 5 warm-up requests.
- **Quality evaluation** wikitext-2-raw-v1 `validation` split, 261,698 scored tokens.
- **Calibration** `allenai/c4` (en, train), 64 windows of 512 tokens, seed 0.
- **Runtime** PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 5.10.2.
