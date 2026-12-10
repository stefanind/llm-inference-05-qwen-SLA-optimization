"""Format a benchmark JSON report as a readable Markdown table."""

import argparse
import json
from pathlib import Path


def mib(byte_count):
    return f"{byte_count / 1024**2:,.2f} MiB"


def status(passed):
    return "PASS" if passed else "FAIL"


def markdown_table(headers, rows):
    cells = [headers, *rows]
    widths = [max(3, max(map(len, column))) for column in zip(*cells)]
    cells.insert(1, tuple("-" * width for width in widths))
    return "\n".join(
        "| " + " | ".join(value.ljust(width) for value, width in zip(row, widths)) + " |"
        for row in cells
    )


def format_report(report):
    workload = report["workload"]
    environment = report["environment"]
    quality = report["quality"]
    latency = report["latency"]
    limits = report["limits"]
    sla = report["sla"]
    checks = sla["checks"]
    variant = report["variant"]
    perplexity_limit = report["reference"]["perplexity"] * limits["perplexity_ratio"]
    calibration = report.get("calibration")

    if workload["smoke"]:
        summary = "**Smoke run.** A full run is required to qualify for the candidate SLA."
    elif latency is None:
        summary = "**Quality-only run.** This run measured perplexity and resident weights."
    elif variant == "fp16":
        summary = "**FP16 reference.** Candidate targets are shown for comparison."
    else:
        summary = f"**Candidate SLA {status(sla['passes'])}.**"

    weight_bytes = report["weight_bytes"] if latency is None else latency["weight_bytes"]
    rows = [
        ("GPU-resident weights", mib(weight_bytes), f"<= {mib(limits['weight_bytes'])}", status(checks["weights"])),
        ("Perplexity", f"{quality['perplexity']:.3f} ({sla['perplexity_ratio']:.3f}x FP16)",
         f"<= {perplexity_limit:.3f} ({limits['perplexity_ratio']:.2f}x FP16)", status(checks["quality"])),
    ]
    runs = []
    if latency is not None:
        completed = latency["completed_requests"]
        runs = latency.get("runs", [])
        run_count = len(runs) or 1
        timed = workload["timed_requests"] * run_count
        required = limits["completed_requests"] * run_count
        latency_label = "Median run p95" if runs else "p95"
        rows.insert(1, ("Peak CUDA allocation", mib(latency["peak_cuda_allocated_bytes"]), "-", "-"))
        rows.extend([
            (f"{latency_label} time to first token", f"{latency['p95_ttft_ms']:.2f} ms",
             f"<= {limits['p95_ttft_ms']:g} ms", status(checks["ttft"])),
            (f"{latency_label} decode time", f"{latency['p95_decode_ms_per_token']:.2f} ms/token",
             f"<= {limits['p95_decode_ms_per_token']:g} ms/token", status(checks["decode"])),
            ("Completed requests", f"{completed:,} / {timed:,}",
             f"{required:,} / {required:,}", status(checks["reliability"])),
        ])
    lines = [
        "# Qwen quantization benchmark",
        "",
        f"`{workload['model']}` on **{environment['gpu']}** with variant `{variant}`.",
        "",
        summary,
        "",
        markdown_table(("Metric", "Measured", "Candidate target", "Result"), rows),
        "",
    ]
    if latency is not None:
        lines.append(
            f"- **Workload** Batch size {workload['batch_size']}, {workload['prompt_tokens']} input tokens, "
            f"{workload['output_tokens']} generated tokens, {workload['warmup_requests']} warm-up requests."
        )
    lines.append(
        f"- **Quality evaluation** {workload['dataset_config']} `{workload['quality_split']}` split, "
        f"{quality['scored_tokens']:,} scored tokens."
    )
    if calibration:
        lines.append(
            f"- **Calibration** `{calibration['dataset']}` ({calibration['config']}, {calibration['split']}), "
            f"{calibration['windows']} windows of {calibration['window_tokens']} tokens, seed {calibration['seed']}."
        )
    lines.extend([
        f"- **Runtime** PyTorch {environment['torch']}, CUDA {environment['cuda']}, "
        f"Transformers {environment['transformers']}.",
        "",
    ])
    if runs:
        ttft_min, ttft_max = latency["p95_ttft_ms_range"]
        decode_min, decode_max = latency["p95_decode_ms_per_token_range"]
        lines.extend([
            "## Latency runs",
            "",
            f"Each run has {workload['warmup_requests']} warm-ups and {workload['timed_requests']} timed requests.",
            "",
            markdown_table(
                ("Run", "p95 TTFT", "p95 decode", "Completed", "SLA"),
                [
                    (str(index), f"{run['p95_ttft_ms']:.2f} ms",
                     f"{run['p95_decode_ms_per_token']:.2f} ms/token",
                     f"{run['completed_requests']} / {workload['timed_requests']}",
                     status(run["sla"]["passes"]))
                    for index, run in enumerate(runs, start=1)
                ],
            ),
            "",
            f"- **Run p95 TTFT range** {ttft_min:.2f} to {ttft_max:.2f} ms.",
            f"- **Run p95 decode range** {decode_min:.2f} to {decode_max:.2f} ms/token.",
            "",
        ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="JSON report produced by benchmark.py")
    parser.add_argument("--output", type=Path, help="Destination Markdown file. Defaults to standard output.")
    args = parser.parse_args()

    if args.output and args.output.resolve() == args.report.resolve():
        parser.error("--output must be different from the input report")
    try:
        report = json.loads(args.report.read_text(encoding="utf-8-sig"))
        markdown = format_report(report)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f"Could not read benchmark report {args.report}: {error}")

    if args.output:
        try:
            args.output.write_text(markdown, encoding="utf-8")
        except OSError as error:
            parser.error(f"Could not write Markdown to {args.output}: {error}")
    else:
        print(markdown, end="")


if __name__ == "__main__":
    main()
