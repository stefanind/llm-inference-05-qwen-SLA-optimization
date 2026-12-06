# Qwen2.5-0.5B quantization benchmark

Measure how much GPU-resident weight storage you can remove while meeting quality and latency targets on one T4. The FP16 reference and quantized candidates use the same PyTorch harness, Qwen checkpoint revision, tokenizer, and WikiText-2 raw data revision.

## Run a quantized candidate

`mixed_precision.py` implements round-to-nearest quantization with packed INT4 MLP projections (64 weights per group) and one shared row-wise INT8 embedding and output matrix. Attention, RMSNorm, and the KV cache retain FP16. The PyTorch reference path dequantizes weights for each linear operation. The measured latency includes that work.

On Colab, upload `mixed_precision.py` and the matching `fp16-validation.json` alongside `benchmark.py`. Run this command in a terminal or add `!` at the start in a notebook cell.

```sh
python benchmark.py --candidate mixed_precision:load_model --reference fp16-validation.json --output mixed-validation.json
```

Expose a function such as `load_model(*, model_id, revision, device)` in an importable module. Have it load and quantize the supplied checkpoint and return a `torch.nn.Module` on the supplied device. The module must accept Qwen's Transformers forward arguments, including `past_key_values` and `logits_to_keep`, and return logits plus a Transformers KV cache when caching is enabled. Register packed weights, quantization metadata, and persistent copies as parameters or buffers backed by real tensor storage so the harness can inspect placement and count bytes.

```sh
python benchmark.py --candidate my_quantizer:load_model --reference results/fp16-validation.json --output results/quantized-validation.json
```

Use the WikiText-2 raw training split for calibration and validation results to choose your candidate. For the final check, run the FP16 reference once with `--split test`, then run the selected candidate with `--split test` and pass that report to `--reference`.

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
