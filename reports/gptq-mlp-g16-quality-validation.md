# Qwen quantization benchmark

`Qwen/Qwen2.5-0.5B` on **Tesla T4** with variant `gptq_mixed:load_group16`.

**Quality-only run.** This run measured perplexity and resident weights.

| Metric               | Measured             | Candidate target       | Result |
| -------------------- | -------------------- | ---------------------- | ------ |
| GPU-resident weights | 401.29 MiB           | <= 384.00 MiB          | FAIL   |
| Perplexity           | 18.774 (1.042x FP16) | <= 18.919 (1.05x FP16) | PASS   |

- **Quality evaluation** wikitext-2-raw-v1 `validation` split, 261,698 scored tokens.
- **Calibration** `Salesforce/wikitext` (wikitext-2-raw-v1, train), 64 windows of 512 tokens, seed 0.
- **Runtime** PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 5.10.2.
