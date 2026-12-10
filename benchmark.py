"""Measure weight-only quantization of Qwen2.5-0.5B on one CUDA device."""

import argparse
import importlib
import json
from pathlib import Path

import torch

from benchmark_inputs import (
    DATASET_CONFIG,
    DATASET_ID,
    DATASET_REVISION,
    MODEL_ID,
    MODEL_REVISION,
    OUTPUT_TOKENS,
    PROMPT_TOKENS,
    TIMED_REQUESTS,
    WINDOW_TOKENS,
    load_fp16,
    read_tokens,
)
from benchmark_metrics import (
    LIMITS,
    measure_latency,
    measure_perplexity,
    resident_weight_bytes,
    score_quality,
    summarize_latency,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Destination for the JSON report")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--candidate", metavar="MODULE:FUNCTION", help="Load your quantized model")
    parser.add_argument("--reference", type=Path, help="FP16 report from the matching workload")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--latency-runs", type=int, default=1, help="Number of latency runs (default: 1)"
    )
    mode.add_argument("--quality-only", action="store_true", help="Score perplexity and weights without timing requests")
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
    }
    if not args.quality_only:
        workload.update(
            batch_size=1,
            prompt_tokens=PROMPT_TOKENS,
            output_tokens=OUTPUT_TOKENS,
            warmup_requests=warmup_requests,
            timed_requests=timed_requests,
        )
    workload["smoke"] = args.smoke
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
        reference_workload = reference.get("workload", {})
        if args.quality_only and isinstance(reference_workload, dict):
            reference_workload = {key: reference_workload.get(key) for key in workload}
        if (
            reference.get("variant") != "fp16"
            or reference_workload != workload
            or reference.get("environment") != environment
        ):
            parser.error("Use an FP16 report from the same workload, GPU model, and runtime versions")
        loader = getattr(importlib.import_module(module), function)

    print(f"Preparing the tokenizer and WikiText-2 {args.split} data", flush=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    if not args.quality_only:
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

    latency_runs = []
    if not args.quality_only:
        print(f"Each run has {timed_requests} timed requests after {warmup_requests} warm-ups", flush=True)
        for run in range(1, run_count + 1):
            print(f"Latency run {run}/{run_count}", flush=True)
            latency_runs.append(measure_latency(model, prompts, device, warmup_requests))

    print(f"Scoring {variant} perplexity on {args.split}", flush=True)
    quality = measure_perplexity(model, quality_tokens, device)
    weight_bytes = resident_weight_bytes(model, device)
    for run in latency_runs:
        run["weight_bytes"] = max(run["weight_bytes"], weight_bytes)

    reference_perplexity = reference["quality"]["perplexity"] if reference else quality["perplexity"]
    if args.quality_only:
        latency = None
        sla = score_quality(quality, weight_bytes, reference_perplexity)
    else:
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
    if args.quality_only:
        report["weight_bytes"] = weight_bytes
    if (calibration := getattr(model, "calibration_metadata", None)) is not None:
        report["calibration"] = calibration

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    reported_weights = weight_bytes if args.quality_only else latency["weight_bytes"]
    print(f"Weights: {reported_weights / 1024**2:.2f} MiB | PPL: {quality['perplexity']:.3f}")
    if args.quality_only and args.candidate and not args.smoke:
        threshold = reference_perplexity * LIMITS["perplexity_ratio"]
        print(f"Perplexity target: {'PASS' if sla['checks']['quality'] else 'FAIL'} (<= {threshold:.3f})")
    if latency is not None:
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
