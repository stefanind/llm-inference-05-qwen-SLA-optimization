# Qwen quantization benchmark

`Qwen/Qwen2.5-0.5B` on **Tesla T4** with variant `fp16`.

**FP16 reference.** Candidate targets are shown for comparison.

| Metric                  | Measured             | Candidate target       | Result |
| ----------------------- | -------------------- | ---------------------- | ------ |
| GPU-resident weights    | 942.29 MiB           | <= 384.00 MiB          | FAIL   |
| Peak CUDA allocation    | 982.18 MiB           | -                      | -      |
| Perplexity              | 18.018 (1.000x FP16) | <= 18.919 (1.05x FP16) | PASS   |
| p95 time to first token | 42.25 ms             | <= 300 ms              | PASS   |
| p95 decode time         | 30.92 ms/token       | <= 30 ms/token         | FAIL   |
| Completed requests      | 100 / 100            | 100 / 100              | PASS   |

- **Workload** Batch size 1, 512 input tokens, 128 generated tokens, 5 warm-up requests.
- **Quality evaluation** wikitext-2-raw-v1 `validation` split, 261,698 scored tokens.
- **Runtime** PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 5.10.2.
