# Qwen2.5-0.5B quantization benchmark

Measure how much GPU-resident weight storage you can remove while meeting quality and latency targets on one T4. The FP16 reference and quantized candidates use the same PyTorch harness, Qwen checkpoint revision, tokenizer, and WikiText-2 raw data revision.

## What the report measures

| Metric | Candidate target |
| --- | --- |
| GPU-resident weight storage | At most 384 MiB |
| Perplexity on the selected split | At most 1.05× FP16 |
| p95 time to first token | At most 300 ms |
| p95 time per decode token | At most 30 ms/token |
| Completed requests | 100 of 100 |

- **Latency** uses CUDA events around prefill and cached greedy decoding. Each request starts with a 512-token prompt on the GPU and generates exactly 128 tokens, including any EOS token along the way. Decode time per request is the time from the first to the last generated token divided by 127. The p95 is the 95th value in the sorted set of 100 measurements. Batch size is 1 and the cache is fresh for each request.
- **Perplexity** uses teacher-forced next-token scoring in consecutive windows of up to 512 tokens. It skips the first token in each window and divides total negative log-likelihood by the total number of scored tokens before exponentiating.
- **Memory** counts distinct storage for registered parameters and buffers, including padding present in those allocations and any tracked quantization metadata. Tied weights that share storage count once. The report also gives peak PyTorch CUDA allocation during the timed phase. The harness checks that the weights and warm-up KV caches are on the same GPU, with FP16 KV tensors.

The output JSON includes per-request latency samples, runtime versions, benchmark settings, and the SLA checks. An execution error aborts the run. Among configurations that pass, the smallest `latency.weight_bytes` wins.

## GPTQ with group-64 MLPs and a group-32 tied table

On a Colab T4, upload `benchmark.py`, `benchmark_inputs.py`, `benchmark_metrics.py`, `gptq_mixed.py`, `mixed_precision.py`, and `requirements.txt`. Use an FP16 reference from the same workload and runtime. This candidate calibrates on WikiText-2 train and evaluates on WikiText-2 validation. It packs the MLPs in INT4 and uses a single shared INT8 table for the token embeddings and output head.

```bash
python benchmark.py --candidate gptq_mixed:load_mlp64_embedding32 \
  --reference results/fp16-validation.json \
  --output results/gptq-mlp-g64-embed-g32-validation.json
```
