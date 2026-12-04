"""Export tables and figures from the local parallel inference benchmark."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-workload", type=Path)
    args = parser.parse_args()
    report = json.loads(args.results.read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)
    cpu = report["cpu"]
    workers = sorted(cpu, key=int)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].bar(workers, [cpu[w]["images_per_second"] for w in workers], color="#386b4e")
    axes[0].set(xlabel="CPU worker processes", ylabel="Images per second", title="CPU throughput")
    for w in workers:
        http = cpu[w]["http"]
        clients = sorted(http, key=int)
        axes[1].plot([int(c) for c in clients], [http[c]["p95_response_seconds"] for c in clients],
                     marker="o", label=f"{w} workers")
    axes[1].set(xlabel="Concurrent clients", ylabel="p95 response time, seconds", title="Local HTTP requests")
    axes[1].legend()
    fig.savefig(args.output / "cpu-and-concurrency.png", dpi=180)
    plt.close(fig)
    lines = [
        "# Parallel crop inference results", "",
        "Measured local execution with the frozen seven-crop classifiers. Each image is decoded and preprocessed inside the measured workload.",
        "", "| CPU workers | Median seconds | Images/s | Speedup | Peak process-tree RSS, GiB | Top-1 agreement |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for w in workers:
        c = cpu[w]
        lines.append(f'| {w} | {c["median_seconds"]:.2f} | {c["images_per_second"]:.2f} | {c["speedup"]:.2f} | '
                     f'{c["peak_tree_rss_bytes"] / 2**30:.2f} | {c["top1_matches"]}/{c["count"]} |')
    if args.gpu_workload:
        workload = json.loads(args.gpu_workload.read_bytes())
        if workload["input_result_sha256"] != hashlib.sha256(args.results.read_bytes()).hexdigest():
            raise ValueError("GPU workload belongs to a different benchmark result")
        matched = all(r["top1_matches"] == r["count"] for r in workload["agreement_by_repetition"])
        lines.extend(["", f'The complete {len(report["rows"])}-photo GPU workload with batch size '
                      f'{workload["batch_size"]} took {workload["median_seconds"]:.2f} seconds, '
                      f'{workload["images_per_second"]:.2f} images/s and '
                      f'{workload["speedup_vs_single_cpu_thread"]:.2f} times the single-thread CPU throughput. '
                      f'This is the median of {len(workload["seconds"])} complete runs with decoding and preprocessing included. '
                      f'Both encoders remain resident on the GPU. Full label agreement in every repetition: {matched}. '
                      f'Peak allocated GPU memory was {workload["peak_allocated_bytes"] / 2**30:.2f} GiB.'])
    lines.extend(["", "Each CPU process has one numerical compute thread. Startup and initial warmup are recorded separately. Check warmup_process_ids against the worker count. If fewer workers completed the initial warmup tasks, the first CPU trial may include remaining startup or warmup. The maintained runner uses a barrier to avoid this. RSS samples include the parent and may count shared pages repeatedly.",
                  "", "| CPU workers | Concurrent clients | Requests | Throughput, images/s | Median response, s | p95 response, s | Top-1 agreement |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for w in workers:
        for clients, h in cpu[w]["http"].items():
            lines.append(f'| {w} | {clients} | {h["requests"]} | {h["images_per_second"]:.2f} | '
                         f'{h["median_response_seconds"]:.2f} | {h["p95_response_seconds"]:.2f} | {h["top1_matches"]}/{h["count"]} |')
    lines.extend(["", "The server accepts fixture indexes over loopback HTTP and schedules the corresponding local photo on a process pool. Request times include the network call, server waiting, decoding, and inference. They exclude mobile upload and AWS. Agreement counts use the final repetition. Every request must succeed for the runner to complete.",
                  "", "| Crop | GPU batch size | Median seconds | Images/s | Prepared compute seconds | Peak allocated GPU MiB | Top-1 agreement |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    if report["gpu"]:
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for crop, data in report["gpu"].items():
            valid = {b: v for b, v in data["batches"].items() if not v.get("out_of_memory")}
            ax.plot([int(b) for b in valid], [v["images_per_second"] for v in valid.values()], marker="o", label=crop)
            for batch, g in valid.items():
                lines.append(f'| {crop} | {batch} | {g["median_seconds"]:.3f} | {g["images_per_second"]:.2f} | '
                             f'{g["prepared_compute"]["median_seconds"]:.3f} | {g["peak_allocated_bytes"]/2**20:.0f} | '
                             f'{g["top1_matches"]}/{g["count"]} |')
        ax.set(xlabel="GPU batch size", ylabel="Images per second", title="GPU throughput with image preparation")
        ax.legend(ncol=2)
        fig.savefig(args.output / "gpu-batches.png", dpi=180)
        plt.close(fig)
    lines.extend(["", "GPU results use FP32 with TF32 disabled. CUDA is synchronized around timing. Prepared compute uses tensors already on the GPU and includes head scoring and result transfer. Peak GPU allocation includes the prepared input cache.",
                  "", "These photos are development inputs. Prediction agreement measures implementation consistency. It does not establish disease accuracy on new farms.",
                  "", f'Model manifest SHA-256 {report["manifest_sha256"]}.',
                  f'Input manifest SHA-256 {report["photos_sha256"]}.', ""])
    (args.output / "results.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
