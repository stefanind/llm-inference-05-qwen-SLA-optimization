# Qwen2.5-0.5B quantization benchmark

Measure how much GPU-resident weight storage you can remove while meeting quality and latency targets on one T4. The FP16 reference and quantized candidates use the same PyTorch harness, Qwen checkpoint revision, tokenizer, and WikiText-2 raw data revision.

## Navigate the repository

Start in the experiment logbook to follow the runs in order, beginning with the FP16 baseline. Open a Markdown report for the SLA table and the JSON file with the same name for the raw measurements.

| Path | What's inside |
| --- | --- |
| [experiment_logbook/](experiment_logbook/) | Numbered experiment notes covering the motivation, setup, results, and next decisions. |
| [profile_traces/](profile_traces/) | JSON objects of the profile traces to be opened in Perfetto. |
| [reports/](reports/) | Readable Markdown tables with measured values, targets, and pass/fail checks. |
| [results/](results/) | Raw benchmark JSON with workload settings, quality and memory measurements, and per-request timings when measured. |
| [benchmark.py](benchmark.py) | Command-line entry point for the FP16 baseline and quantized candidates. It coordinates each run and writes the JSON result. |
| [benchmark_inputs.py](benchmark_inputs.py) | Pinned model and dataset revisions, workload sizes, model loading, and WikiText-2 and C4 token loading. |
| [benchmark_metrics.py](benchmark_metrics.py) | Perplexity scoring, resident weight accounting, CUDA latency timing, and SLA checks. |
| [profile_decode.py](profile_decode.py) | Captures and compares CPU and CUDA traces for FP16 and the 128-window GPTQ candidate. |
| [gptq_mixed.py](gptq_mixed.py) | GPTQ calibration, the quantization solver, and candidate loaders for the tested group sizes and precisions. |
| [mixed_precision.py](mixed_precision.py) | INT4 packing, INT8 weight handling, tied embedding and output-head modules, and the round-to-nearest candidate. |
| [format_report.py](format_report.py) | Converts a JSON result into a Markdown report. |
| [requirements.txt](requirements.txt) | Pinned Python dependencies for the benchmark. |
| [README.md](README.md) | Project scope, repository guide, and benchmark definitions. |
| [.gitignore](.gitignore) | Keeps local notebooks and algorithm exploration out of version control. |
| `colab.ipynb` | Local notebook for checking the T4 runtime, running the benchmark, and downloading results. Git-ignored. |
| `algorithm_implementations/` | Local exploration notebooks for GPTQ and AWQ. Git-ignored. |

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
