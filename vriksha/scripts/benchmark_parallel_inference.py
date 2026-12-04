"""Benchmark local crop inference with CPU processes, GPU batches, and HTTP clients."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import multiprocessing as mp
from pathlib import Path
import platform
import statistics
from threading import Event, Thread
import time
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageOps
import psutil
import torch

from vriksha.external import file_sha256
from vriksha.models import descriptor_features, separate_token_blocks
from vriksha.research import ResearchModels


MODELS = None
ROWS = None
BARRIER = None


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def photo(row):
    with Image.open(row["path"]) as original:
        return ImageOps.exif_transpose(original).convert("RGB")


def initialize(manifest, digest, rows, threads, barrier=None):
    global MODELS, ROWS, BARRIER
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    MODELS = ResearchModels(manifest, digest, verify_encoder_weights=False)
    ROWS = rows
    BARRIER = barrier
    # Every process owns its models and serves one inference at a time.
    for crop in dict.fromkeys(row["crop"] for row in rows):
        MODELS.prepare(crop)


def infer(index):
    row = ROWS[index]
    scores = MODELS.scores(row["crop"], photo(row))
    return {"index": index, "prediction": MODELS.heads[row["crop"]].labels[int(scores.argmax())],
            "scores": scores.tolist()}


def warm(_):
    for index in (0, len(ROWS) - 1):
        infer(index)
    if BARRIER is not None:
        BARRIER.wait(timeout=180)
    import os
    return os.getpid()


@contextmanager
def memory_sample():
    stop = Event()
    result = {"peak_tree_rss_bytes": 0}
    process = psutil.Process()

    def sample():
        while not stop.is_set():
            total = 0
            for item in [process, *process.children(recursive=True)]:
                try:
                    total += item.memory_info().rss
                except psutil.Error:
                    pass
            result["peak_tree_rss_bytes"] = max(total, result["peak_tree_rss_bytes"])
            stop.wait(.05)

    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield result
    finally:
        stop.set()
        thread.join()


def summarize(times, count):
    median = statistics.median(times)
    return {"seconds": times, "median_seconds": median, "images_per_second": count / median}


def parity(actual, expected):
    actual = sorted(actual, key=lambda row: row["index"])
    expected = sorted(expected, key=lambda row: row["index"])
    assert [r["index"] for r in actual] == [r["index"] for r in expected]
    return {"top1_matches": sum(a["prediction"] == b["prediction"] for a, b in zip(actual, expected)),
            "count": len(expected),
            "max_score_difference": max(float(np.max(np.abs(np.asarray(a["scores"]) - np.asarray(b["scores"]))))
                                        for a, b in zip(actual, expected))}


def http_experiment(pool, rows, reference, repeats):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if self.path != "/classify" or size > 100:
                    raise ValueError("Invalid request")
                index = json.loads(self.rfile.read(size))["index"]
                if type(index) is not int or not 0 <= index < len(rows):
                    raise ValueError("Unknown fixture")
                output = pool.submit(infer, index).result()
                content = json.dumps(output).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            except Exception:
                self.send_error(500)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/classify"
    # Two distinct photos per crop give 14 actual requests for each trial.
    indexes = [i for crop in sorted({r["crop"] for r in rows})
               for i in [j for j, row in enumerate(rows) if row["crop"] == crop][:2]]

    def client(index):
        start = time.perf_counter()
        with urlopen(Request(url, json.dumps({"index": index}).encode(),
                             {"Content-Type": "application/json"}), timeout=180) as response:
            output = json.load(response)
        return output, time.perf_counter() - start

    results = {}
    try:
        for concurrency in (1, 2, 5, 10):
            times, latency, answers = [], [], []
            for _ in range(repeats):
                start = time.perf_counter()
                with ThreadPoolExecutor(concurrency) as clients:
                    outputs = list(clients.map(client, indexes))
                times.append(time.perf_counter() - start)
                latency.extend(seconds for _, seconds in outputs)
                answers = [row for row, _ in outputs]
            expected = [reference[i] for i in indexes]
            result = {**summarize(times, len(indexes)),
                      "median_response_seconds": statistics.median(latency),
                      "p95_response_seconds": float(np.quantile(latency, .95)),
                      "requests": len(latency), "failures": 0, **parity(answers, expected)}
            results[str(concurrency)] = result
            print("HTTP", concurrency, round(result["images_per_second"], 2), flush=True)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    return results


def cpu(args, report):
    rows = report["rows"]
    reference = report.get("reference")
    for workers in args.workers:
        key = str(workers)
        if len(report["cpu"].get(key, {}).get("http", {})) == 4:
            continue
        with memory_sample() as memory:
            start = time.perf_counter()
            context = mp.get_context("spawn")
            with ProcessPoolExecutor(workers, mp_context=context, initializer=initialize,
                                     initargs=(str(args.manifest), report["manifest_sha256"], rows, args.threads,
                                               context.Barrier(workers))) as pool:
                ready = list(pool.map(warm, range(workers)))
                startup = time.perf_counter() - start
                times = []
                for _ in range(args.repeats):
                    start = time.perf_counter()
                    answers = list(pool.map(infer, range(len(rows))))
                    times.append(time.perf_counter() - start)
                    print("CPU trial", workers, len(times), round(times[-1], 2), flush=True)
                if reference is None:
                    reference = answers
                    report["reference"] = reference
                result = {**summarize(times, len(rows)), **parity(answers, reference),
                          "startup_seconds": startup, "warmup_process_ids": sorted(set(ready))}
                result["http"] = {}
                result["speedup"] = report["cpu"]["1"]["median_seconds"] / result["median_seconds"] if workers != 1 else 1
                result.update(memory)
                report["cpu"][key] = result
                write(args.output, report)
                result["http"] = http_experiment(pool, rows, reference, args.repeats)
            result.update(memory)
        result["speedup"] = report["cpu"]["1"]["median_seconds"] / result["median_seconds"] if workers != 1 else 1
        report["cpu"][key] = result
        write(args.output, report)
        print("CPU workers", workers, result["median_seconds"], "speedup", result["speedup"], flush=True)


@torch.inference_mode()
def gpu(args, report):
    if not torch.cuda.is_available():
        report["gpu_unavailable"] = True
        return
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models = ResearchModels(args.manifest, report["manifest_sha256"], verify_encoder_weights=False)
    grouped = {}
    for i, row in enumerate(report["rows"]):
        grouped.setdefault(row["crop"], []).append(i)
    report["gpu_name"] = torch.cuda.get_device_name()
    for crop, indexes in grouped.items():
        start = time.perf_counter()
        name = models.crop_encoders[crop]
        encoder = models._encoder(name).to("cuda").eval()
        torch.cuda.synchronize()
        startup = time.perf_counter() - start
        head = models.heads[crop]

        def execute(batch_size, prepared=None):
            outputs = []
            for offset in range(0, len(indexes), batch_size):
                subset = indexes[offset:offset + batch_size]
                pixels = (torch.stack([models.transforms[name](photo(report["rows"][i])) for i in subset])
                          if prepared is None else prepared[offset:offset + batch_size])
                tokens = encoder(pixel_values=pixels.to("cuda")).last_hidden_state
                features = (separate_token_blocks(tokens) if name == "large" else descriptor_features(
                    torch.cat((tokens[:, 0], tokens[:, 1:].mean(1)), 1), "cls_patch"))
                scores = head.scores(features.cpu().numpy())
                outputs.extend({"index": i, "prediction": head.labels[int(s.argmax())], "scores": s.tolist()}
                               for i, s in zip(subset, scores))
            return outputs

        results = {}
        preparation_start = time.perf_counter()
        prepared = torch.stack([models.transforms[name](photo(report["rows"][i])) for i in indexes]).to("cuda")
        torch.cuda.synchronize()
        preparation = time.perf_counter() - preparation_start
        for batch_size in args.batches:
            try:
                execute(batch_size)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                times, model_times = [], []
                for _ in range(args.repeats):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    answers = execute(batch_size)
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - start)
                    start = time.perf_counter()
                    execute(batch_size, prepared)
                    torch.cuda.synchronize()
                    model_times.append(time.perf_counter() - start)
                results[str(batch_size)] = {**summarize(times, len(indexes)),
                    **parity(answers, [report["reference"][i] for i in indexes]),
                    "prepared_compute": summarize(model_times, len(indexes)),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                results[str(batch_size)] = {"out_of_memory": True}
            print("GPU", crop, batch_size, results[str(batch_size)].get("median_seconds"), flush=True)
        report["gpu"][crop] = {"startup_seconds": startup, "preparation_seconds": preparation, "batches": results}
        write(args.output, report)
        del prepared
        encoder.cpu()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--phase", choices=["cpu", "gpu", "all"], default="all")
    args = parser.parse_args()
    if args.repeats < 1 or min(args.workers + args.batches + [args.threads]) < 1 or args.workers[0] != 1:
        parser.error("Use positive settings and start with one CPU worker")
    rows = json.loads(args.photos.read_bytes())
    for row in rows:
        if file_sha256(row["path"]) != row["file_sha256"]:
            raise ValueError("A benchmark image changed")
    digest = file_sha256(args.manifest)
    # Verify all packaged weights once before any processes start.
    ResearchModels(args.manifest, digest)
    config = {"workers": args.workers, "batches": args.batches, "threads_per_worker": args.threads, "repeats": args.repeats}
    report = {"rows": rows, "manifest_sha256": digest, "photos_sha256": file_sha256(args.photos),
              "runner_sha256": file_sha256(__file__), "configuration": config, "cpu": {}, "gpu": {},
              "hardware": {"platform": platform.platform(), "logical_cpus": psutil.cpu_count(),
                           "physical_cpus": psutil.cpu_count(logical=False), "ram_bytes": psutil.virtual_memory().total,
                           "torch": torch.__version__, "precision": "FP32; TF32 disabled"},
              "scope": "Local inference scheduling benchmark on research photos. No accuracy qualification.",
              "memory_note": "Sampled sum of process-tree RSS includes parent and can count shared pages more than once.",
              "http_note": "Loopback HTTP posts fixture indexes. Each server process decodes and classifies the local photo. Excludes mobile upload and AWS."}
    if args.output.exists():
        previous = json.loads(args.output.read_bytes())
        for key in ("manifest_sha256", "photos_sha256", "runner_sha256", "configuration"):
            if previous[key] != report[key]:
                raise ValueError(f"Cannot resume a different experiment: {key}")
        report = previous
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.phase in ("all", "cpu"):
        cpu(args, report)
    if args.phase in ("all", "gpu"):
        if "reference" not in report:
            parser.error("Run the CPU reference before GPU measurements")
        gpu(args, report)
    write(args.output, report)


if __name__ == "__main__":
    main()
