"""Compare cached decode on FP16 and the 128-window GPTQ candidate."""

import argparse
import json
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from torch.profiler import ProfilerActivity, profile, record_function

import mixed_precision
from benchmark_inputs import MODEL_ID, MODEL_REVISION, OUTPUT_TOKENS, PROMPT_TOKENS, load_fp16, read_tokens
from benchmark_metrics import check_kv_cache
from gptq_mixed import load_group32_cal128


COMPONENTS = {
    "decode.embedding": "Token embedding",
    "decode.attention": "Attention and KV cache",
    "decode.mlp": "MLP total",
    "decode.mlp.weight_prep": "MLP weight unpacking and dequantization",
    "decode.mlp.linear": "MLP matrix multiplies",
    "decode.head": "Output head total",
    "decode.head.weight_prep": "Output head weight dequantization",
    "decode.head.linear": "Output head matrix multiply",
    "decode.token_selection": "Token selection",
}


def select_token(output):
    return output.logits[:, -1, :].argmax(dim=-1, keepdim=True)


def prefill(model, prompt):
    output = model(input_ids=prompt, use_cache=True, logits_to_keep=1, return_dict=True)
    return select_token(output), output.past_key_values


def decode_steps(model, token, cache, steps):
    for _ in range(steps):
        output = model(
            input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1, return_dict=True
        )
        token = select_token(output)
        cache = output.past_key_values
    return cache


def in_range(operation, name):
    @wraps(operation)
    def traced(*args, **kwargs):
        with record_function(name):
            return operation(*args, **kwargs)

    return traced


@contextmanager
def decode_ranges(model):
    modules = [
        (model.get_input_embeddings(), "decode.embedding"),
        (model.get_output_embeddings(), "decode.head"),
    ]
    for layer in model.model.layers:
        modules.extend([(layer.self_attn, "decode.attention"), (layer.mlp, "decode.mlp")])

    with ExitStack() as stack:
        for module, name in modules:
            stack.enter_context(patch.object(module, "forward", in_range(module.forward, name)))
        for name in ("unpack_int4", "dequantize_groups"):
            operation = getattr(mixed_precision, name)
            stack.enter_context(patch.object(mixed_precision, name, in_range(operation, "decode.weight_prep")))
        stack.enter_context(patch(f"{__name__}.select_token", in_range(select_token, "decode.token_selection")))
        yield


def component_times(events, steps):
    totals = dict.fromkeys(COMPONENTS, 0.0)
    for event in events:
        name = event.name
        if name in ("decode.weight_prep", "aten::linear"):
            parent = event.cpu_parent
            while parent is not None and parent.name not in COMPONENTS:
                parent = parent.cpu_parent
            if parent is None or parent.name not in ("decode.mlp", "decode.head"):
                continue
            part = "weight_prep" if name == "decode.weight_prep" else "linear"
            name = f"{parent.name}.{part}"
        if name in totals:
            totals[name] += event.device_time_total
    return {name: time_us / (1000 * steps) for name, time_us in totals.items()}


def gpu_activity(trace_path, steps):
    with trace_path.open(encoding="utf-8") as file:
        events = json.load(file)["traceEvents"]
    intervals = sorted(
        (event["ts"], event["ts"] + event["dur"])
        for event in events
        if event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and event.get("dur", 0) > 0
    )
    if not intervals:
        raise ValueError(f"The profiler captured no GPU activities in {trace_path.name}")

    first_start, end = intervals[0]
    active = end - first_start
    for start, stop in intervals[1:]:
        active += max(0, stop - max(start, end))
        end = max(end, stop)
    return active / (1000 * steps), (end - first_start - active) / (1000 * steps)


@torch.inference_mode()
def profile_model(model, prompt, steps, trace_path):
    """Warm up, time an unprofiled request, then trace a fresh cached request."""
    device = prompt.device
    expected_tokens = prompt.shape[-1] + steps
    token, cache = prefill(model, prompt)
    check_kv_cache(decode_steps(model, token, cache, steps), device, expected_tokens=expected_tokens)
    del cache

    token, cache = prefill(model, prompt)
    torch.cuda.synchronize(device)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    cache = decode_steps(model, token, cache, steps)
    end.record()
    end.synchronize()
    ms_per_token = start.elapsed_time(end) / steps
    del cache

    token, cache = prefill(model, prompt)
    torch.cuda.synchronize(device)
    with decode_ranges(model), profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        with record_function("decode.cached_steps"):
            cache = decode_steps(model, token, cache, steps)
        torch.cuda.synchronize(device)
    check_kv_cache(cache, device, expected_tokens=expected_tokens)
    totals = component_times(trace.events(), steps)
    trace.export_chrome_trace(str(trace_path))
    active_ms, gap_ms = gpu_activity(trace_path, steps)
    return {
        "Unprofiled decode sample": ms_per_token,
        "GPU activity in trace": active_ms,
        "GPU gaps between activities in trace": gap_ms,
        **{label: totals[name] for name, label in COMPONENTS.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=24, help="Cached decode steps per model (default: 24)")
    parser.add_argument("--output-dir", type=Path, default=Path("results/decode-profile"))
    args = parser.parse_args()
    if not 1 <= args.steps < OUTPUT_TOKENS:
        parser.error(f"--steps must be between 1 and {OUTPUT_TOKENS - 1}")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Run on the Colab T4 runtime.")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tokens = read_tokens(tokenizer, "train", limit=PROMPT_TOKENS)
    if tokens.numel() != PROMPT_TOKENS:
        raise ValueError(f"WikiText-2 train must supply a {PROMPT_TOKENS}-token prompt")
    prompt = tokens.unsqueeze(0).to(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for name, loader in (("fp16", load_fp16), ("gptq-cal128", load_group32_cal128)):
        print(f"Loading {name} on {torch.cuda.get_device_name(device)}", flush=True)
        model = loader(model_id=MODEL_ID, revision=MODEL_REVISION, device=device).eval()
        print(f"Profiling {args.steps} cached decode steps for {name}", flush=True)
        results.append(profile_model(model, prompt, args.steps, args.output_dir / f"{name}.json"))
        del model
        torch.cuda.empty_cache()

    fp16, gptq = results
    lines = [
        "# Cached decode profile",
        "",
        f"`{MODEL_ID}` on **{torch.cuda.get_device_name(device)}**. Both models used the same "
        f"{PROMPT_TOKENS}-token WikiText-2 train prompt at batch size 1 and {args.steps} cached decode steps.",
        "",
        f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, Transformers {transformers.__version__}.",
        "",
        "| Measurement | FP16 (ms/token) | GPTQ cal128 (ms/token) | GPTQ - FP16 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, baseline in fp16.items():
        candidate = gptq[label]
        lines.append(f"| {label} | {baseline:.3f} | {candidate:.3f} | {candidate - baseline:+.3f} |")
    lines.extend([
        "",
        "The unprofiled sample is a mean for one request. Component rows report summed CUDA time "
        "per step. Weight preparation and matrix multiplies are included in their component totals. "
        "GPU activity and gaps use the merged GPU timeline from its first to last activity. Use the "
        "regular 100-request benchmark for p95 and SLA checks.",
        "",
        "Open the [FP16 trace](fp16.json) or the [128-window GPTQ trace](gptq-cal128.json).",
        "",
    ])
    summary = "\n".join(lines)
    (args.output_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
