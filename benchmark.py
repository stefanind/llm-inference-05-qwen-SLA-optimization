"""Measure weight-only quantization of Qwen2.5-0.5B on one CUDA device."""

import argparse
import importlib
import itertools
import json
import math
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F


MODEL_ID = "Qwen/Qwen2.5-0.5B"
MODEL_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
DATASET_ID = "Salesforce/wikitext"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_CONFIG = "wikitext-2-raw-v1"
PROMPT_TOKENS = 512
OUTPUT_TOKENS = 128
WINDOW_TOKENS = 512
TIMED_REQUESTS = 100
LIMITS = {
    "weight_bytes": 384 * 1024**2,
    "perplexity_ratio": 1.05,
    "p95_ttft_ms": 300.0,
    "p95_decode_ms_per_token": 30.0,
    "completed_requests": TIMED_REQUESTS,
}


def load_fp16(*, model_id, revision, device):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.float16, attn_implementation="sdpa"
    )
    return model.to(device)


def read_tokens(tokenizer, split, limit=None):
    from huggingface_hub import hf_hub_download
    from pyarrow.parquet import read_table

    path = hf_hub_download(
        DATASET_ID,
        f"{DATASET_CONFIG}/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=DATASET_REVISION,
    )
    rows = read_table(path, columns=["text"])["text"].to_pylist()
    options = {} if limit is None else {"truncation": True, "max_length": limit}
    ids = tokenizer.encode("\n".join(rows), add_special_tokens=False, verbose=False, **options)
    return torch.tensor(ids, dtype=torch.long)


def resident_weight_bytes(model, device):
    allocations = {}
    tensors = itertools.chain(model.named_parameters(), model.named_buffers())
    for name, tensor in tensors:
        if tensor.device != device:
            raise ValueError(f"{name} is on {tensor.device}, expected {device}")
        storage = tensor.untyped_storage()
        if storage.nbytes():
            allocations[storage.data_ptr()] = storage.nbytes()
    return sum(allocations.values())


@torch.inference_mode()
def measure_perplexity(model, tokens, device):
    total_loss = 0.0
    scored_tokens = 0
    for window in tokens.split(WINDOW_TOKENS):
        if window.numel() < 2:
            continue
        window = window.to(device)
        output = model(input_ids=window[:-1].unsqueeze(0), use_cache=False, return_dict=True)
        loss = F.cross_entropy(output.logits[0].float(), window[1:], reduction="sum")
        total_loss += loss.item()
        scored_tokens += window.numel() - 1
    if scored_tokens == 0 or not math.isfinite(total_loss):
        raise ValueError("Perplexity scoring requires tokens and finite losses")
    mean_loss = total_loss / scored_tokens
    return {"perplexity": math.exp(mean_loss), "mean_nll": mean_loss, "scored_tokens": scored_tokens}


def decode(model, prompt, first_token_ready=None):
    output = model(input_ids=prompt, use_cache=True, logits_to_keep=1, return_dict=True)
    next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    if first_token_ready is not None:
        first_token_ready()

    for _ in range(OUTPUT_TOKENS - 1):
        output = model(
            input_ids=next_token,
            past_key_values=output.past_key_values,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return next_token, output.past_key_values


def check_kv_cache(cache, device):
    if cache is None or not cache.layers:
        raise ValueError("Expected a Transformers KV cache")
    expected = PROMPT_TOKENS + OUTPUT_TOKENS - 1
    if cache.get_seq_length() != expected:
        raise ValueError(f"Expected {expected} cached tokens after decoding")
    for layer in cache.layers:
        for tensor in (layer.keys, layer.values):
            if tensor is None or tensor.device != device or tensor.dtype != torch.float16:
                raise ValueError(f"The KV cache must use FP16 on {device}")


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


@torch.inference_mode()
def measure_latency(model, prompts, device, warmup_requests):
    for prompt in prompts[:warmup_requests]:
        _, cache = decode(model, prompt.unsqueeze(0).to(device))
        check_kv_cache(cache, device)
        del cache
    torch.cuda.synchronize(device)
    weight_bytes = resident_weight_bytes(model, device)
    torch.cuda.reset_peak_memory_stats(device)

    start, first, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    samples = []
    for prompt in prompts[warmup_requests:]:
        prompt = prompt.unsqueeze(0).to(device)
        start.record()
        decode(model, prompt, first.record)
        end.record()
        end.synchronize()
        samples.append({
            "ttft_ms": start.elapsed_time(first),
            "decode_ms_per_token": first.elapsed_time(end) / (OUTPUT_TOKENS - 1),
        })

    return {
        "weight_bytes": max(weight_bytes, resident_weight_bytes(model, device)),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "completed_requests": len(samples),
        "p95_ttft_ms": p95([sample["ttft_ms"] for sample in samples]),
        "p95_decode_ms_per_token": p95([sample["decode_ms_per_token"] for sample in samples]),
        "samples": samples,
    }


def score_sla(quality, latency, reference_perplexity, smoke):
    ratio = quality["perplexity"] / reference_perplexity
    checks = {
        "weights": latency["weight_bytes"] <= LIMITS["weight_bytes"],
        "quality": ratio <= LIMITS["perplexity_ratio"],
        "ttft": latency["p95_ttft_ms"] <= LIMITS["p95_ttft_ms"],
        "decode": latency["p95_decode_ms_per_token"] <= LIMITS["p95_decode_ms_per_token"],
        "reliability": latency["completed_requests"] == LIMITS["completed_requests"],
    }
    return {"perplexity_ratio": ratio, "checks": checks, "passes": not smoke and all(checks.values())}


def summarize_latency(runs, quality, reference_perplexity, smoke):
    if len(runs) == 1:
        latency = runs[0]
        return latency, score_sla(quality, latency, reference_perplexity, smoke)

    scored_runs = [
        {**run, "sla": score_sla(quality, run, reference_perplexity, smoke)} for run in runs
    ]
    latency = {
        "aggregation": "median of run-level p95 values",
        "weight_bytes": max(run["weight_bytes"] for run in runs),
        "peak_cuda_allocated_bytes": max(run["peak_cuda_allocated_bytes"] for run in runs),
        "completed_requests": sum(run["completed_requests"] for run in runs),
        "runs": scored_runs,
    }
    for metric in ("p95_ttft_ms", "p95_decode_ms_per_token"):
        values = [run[metric] for run in runs]
        latency[metric] = median(values)
        latency[f"{metric}_range"] = [min(values), max(values)]

    run_scores = [run["sla"] for run in scored_runs]
    sla = {
        "perplexity_ratio": run_scores[0]["perplexity_ratio"],
        "checks": {key: all(score["checks"][key] for score in run_scores) for key in run_scores[0]["checks"]},
        "passes": all(score["passes"] for score in run_scores),
    }
    return latency, sla


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Destination for the JSON report")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--candidate", metavar="MODULE:FUNCTION", help="Load your quantized model")
    parser.add_argument("--reference", type=Path, help="FP16 report from the matching workload")
    parser.add_argument(
        "--latency-runs", type=int, default=1, help="Number of latency runs (default: 1)"
    )
    parser.add_argument("--smoke", action="store_true", help="Run a short check without SLA certification")
    args = parser.parse_args()

    run_count = args.latency_runs
    if run_count < 1:
        parser.error("--latency-runs must be positive")

    loader = load_fp16
    if args.candidate:
        module, _, function = args.candidate.partition(":")
        if not module or not function or not args.reference:
            parser.error("--candidate requires MODULE:FUNCTION and --reference")
        if args.output.resolve() == args.reference.resolve():
            parser.error("--output and --reference must be different files")
    elif args.reference:
        parser.error("--reference requires --candidate")

    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Run on the T4 with a CUDA build of PyTorch.")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    import transformers

    warmup_requests, timed_requests = (1, 2) if args.smoke else (5, TIMED_REQUESTS)
    workload = {
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dataset": DATASET_ID,
        "dataset_config": DATASET_CONFIG,
        "dataset_revision": DATASET_REVISION,
        "quality_split": args.split,
        "quality_window_tokens": WINDOW_TOKENS,
        "batch_size": 1,
        "prompt_tokens": PROMPT_TOKENS,
        "output_tokens": OUTPUT_TOKENS,
        "warmup_requests": warmup_requests,
        "timed_requests": timed_requests,
        "smoke": args.smoke,
    }
    environment = {
        "gpu": torch.cuda.get_device_name(device),
        "compute_capability": list(torch.cuda.get_device_capability(device)),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
    }
    reference = None
    if args.reference:
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        if (
            reference.get("variant") != "fp16"
            or reference.get("workload") != workload
            or reference.get("environment") != environment
        ):
            parser.error("Use an FP16 report from the same workload, GPU model, and runtime versions")
        loader = getattr(importlib.import_module(module), function)

    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    prompt_count = warmup_requests + timed_requests
    train_tokens = read_tokens(tokenizer, "train", limit=prompt_count * PROMPT_TOKENS)
    if train_tokens.numel() != prompt_count * PROMPT_TOKENS:
        raise ValueError("WikiText-2 train did not provide enough tokens for the latency prompts")
    prompts = train_tokens.reshape(prompt_count, PROMPT_TOKENS)
    quality_limit = 2 * WINDOW_TOKENS if args.smoke else None
    quality_tokens = read_tokens(tokenizer, args.split, limit=quality_limit)

    variant = args.candidate or "fp16"
    print(f"Loading {variant} on {environment['gpu']}", flush=True)
    model = loader(model_id=MODEL_ID, revision=MODEL_REVISION, device=device).eval()
    resident_weight_bytes(model, device)

    print(f"Each run has {timed_requests} timed requests after {warmup_requests} warm-ups", flush=True)
    latency_runs = []
    for run in range(1, run_count + 1):
        print(f"Latency run {run}/{run_count}", flush=True)
        latency_runs.append(measure_latency(model, prompts, device, warmup_requests))

    print(f"Scoring {variant} perplexity on {args.split}", flush=True)
    quality = measure_perplexity(model, quality_tokens, device)
    weight_bytes = resident_weight_bytes(model, device)
    for run in latency_runs:
        run["weight_bytes"] = max(run["weight_bytes"], weight_bytes)

    reference_perplexity = reference["quality"]["perplexity"] if reference else quality["perplexity"]
    latency, sla = summarize_latency(latency_runs, quality, reference_perplexity, args.smoke)
    report = {
        "variant": variant,
        "workload": workload,
        "environment": environment,
        "quality": quality,
        "latency": latency,
        "limits": LIMITS,
        "reference": {"path": str(args.reference) if args.reference else None, "perplexity": reference_perplexity},
        "sla": sla,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Weights: {latency['weight_bytes'] / 1024**2:.2f} MiB | PPL: {quality['perplexity']:.3f}")
    label = "Median run p95" if run_count > 1 else "p95"
    print(
        f"{label} TTFT: {latency['p95_ttft_ms']:.2f} ms | "
        f"{label} decode: {latency['p95_decode_ms_per_token']:.2f} ms/token"
    )
    if args.candidate and not args.smoke:
        print("Candidate SLA: PASS" if sla["passes"] else "Candidate SLA: FAIL")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
