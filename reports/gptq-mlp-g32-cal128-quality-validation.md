# Qwen quantization benchmark

`Qwen/Qwen2.5-0.5B` on **Tesla T4** with variant `gptq_mixed:load_group32_cal128`.

**Candidate SLA FAIL.**

| Metric                  | Measured             | Candidate target       | Result |
| ----------------------- | -------------------- | ---------------------- | ------ |
| GPU-resident weights    | 382.58 MiB           | <= 384.00 MiB          | PASS   |
| Peak CUDA allocation    | 689.06 MiB           | -                      | -      |
| Perplexity              | 18.901 (1.049x FP16) | <= 18.919 (1.05x FP16) | PASS   |
| p95 time to first token | 72.39 ms             | <= 300 ms              | PASS   |
| p95 decode time         | 50.77 ms/token       | <= 30 ms/token         | FAIL   |
| Completed requests      | 100 / 100            | 100 / 100              | PASS   |

- **Workload** Batch size 1, 512 input tokens, 128 generated tokens, 5 warm-up requests.
- **Quality evaluation** wikitext-2-raw-v1 `validation` split, 261,698 scored tokens.
- **Calibration** `Salesforce/wikitext` (wikitext-2-raw-v1, train), 128 windows of 512 tokens, seed 0.
- **Runtime** PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 5.10.2.
