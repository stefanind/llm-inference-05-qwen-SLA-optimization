"""Measure perplexity, resident weights, and decode latency, then score the SLA."""

import itertools
import math
from statistics import median

import torch
import torch.nn.functional as F

from benchmark_inputs import OUTPUT_TOKENS, PROMPT_TOKENS, TIMED_REQUESTS, WINDOW_TOKENS


LIMITS = {
    "weight_bytes": 384 * 1024**2,
    "perplexity_ratio": 1.05,
    "p95_ttft_ms": 300.0,
    "p95_decode_ms_per_token": 30.0,
    "completed_requests": TIMED_REQUESTS,
}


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
    windows = tokens.split(WINDOW_TOKENS)
    for index, window in enumerate(windows, start=1):
        if window.numel() < 2:
            continue
        window = window.to(device)
        output = model(input_ids=window[:-1].unsqueeze(0), use_cache=False, return_dict=True)
        loss = F.cross_entropy(output.logits[0].float(), window[1:], reduction="sum")
        total_loss += loss.item()
        scored_tokens += window.numel() - 1
        if index % 64 == 0:
            print(f"Perplexity progress {index}/{len(windows)} windows", flush=True)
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


def check_kv_cache(cache, device, *, expected_tokens=PROMPT_TOKENS + OUTPUT_TOKENS - 1):
    if cache is None or not cache.layers:
        raise ValueError("Expected a Transformers KV cache")
    if cache.get_seq_length() != expected_tokens:
        raise ValueError(f"Expected {expected_tokens} cached tokens after decoding")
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
    timed_prompts = prompts[warmup_requests:]
    for index, prompt in enumerate(timed_prompts, start=1):
        prompt = prompt.unsqueeze(0).to(device)
        start.record()
        decode(model, prompt, first.record)
        end.record()
        end.synchronize()
        samples.append({
            "ttft_ms": start.elapsed_time(first),
            "decode_ms_per_token": first.elapsed_time(end) / (OUTPUT_TOKENS - 1),
        })
        if index % 10 == 0 or index == len(timed_prompts):
            print(f"Latency progress {index}/{len(timed_prompts)} timed requests", flush=True)

    return {
        "weight_bytes": max(weight_bytes, resident_weight_bytes(model, device)),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "completed_requests": len(samples),
        "p95_ttft_ms": p95([sample["ttft_ms"] for sample in samples]),
        "p95_decode_ms_per_token": p95([sample["decode_ms_per_token"] for sample in samples]),
        "samples": samples,
    }


def score_quality(quality, weight_bytes, reference_perplexity):
    ratio = quality["perplexity"] / reference_perplexity
    checks = {
        "weights": weight_bytes <= LIMITS["weight_bytes"],
        "quality": ratio <= LIMITS["perplexity_ratio"],
    }
    return {"perplexity_ratio": ratio, "checks": checks, "passes": None}


def score_sla(quality, latency, reference_perplexity, smoke):
    sla = score_quality(quality, latency["weight_bytes"], reference_perplexity)
    sla["checks"].update(
        ttft=latency["p95_ttft_ms"] <= LIMITS["p95_ttft_ms"],
        decode=latency["p95_decode_ms_per_token"] <= LIMITS["p95_decode_ms_per_token"],
        reliability=latency["completed_requests"] == LIMITS["completed_requests"],
    )
    sla["passes"] = not smoke and all(sla["checks"].values())
    return sla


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
