"""Time the complete mixed-crop GPU workload after selecting a batch size."""

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from benchmark_parallel_inference import photo, parity, write
from vriksha.external import file_sha256
from vriksha.models import descriptor_features, separate_token_blocks
from vriksha.research import ResearchModels


@torch.inference_mode()
def run(args):
    earlier = json.loads(args.results.read_bytes())
    for row in earlier["rows"]:
        if file_sha256(row["path"]) != row["file_sha256"]:
            raise ValueError("A workload image changed")
    torch.set_num_threads(earlier["configuration"]["threads_per_worker"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.perf_counter()
    models = ResearchModels(args.manifest, earlier["manifest_sha256"])
    groups = {}
    for i, row in enumerate(earlier["rows"]):
        groups.setdefault(row["crop"], []).append(i)
    for name in set(models.crop_encoders.values()):
        models._encoder(name).to("cuda").eval()
    torch.cuda.synchronize()
    startup = time.perf_counter() - started

    def workload():
        answers = []
        for crop, indexes in groups.items():
            name = models.crop_encoders[crop]
            for offset in range(0, len(indexes), args.batch_size):
                subset = indexes[offset:offset + args.batch_size]
                images = torch.stack([models.transforms[name](photo(earlier["rows"][i])) for i in subset])
                tokens = models._encoder(name)(pixel_values=images.to("cuda")).last_hidden_state
                features = (separate_token_blocks(tokens) if name == "large" else descriptor_features(
                    torch.cat((tokens[:, 0], tokens[:, 1:].mean(1)), 1), "cls_patch"))
                scores = models.heads[crop].scores(features.cpu().numpy())
                answers.extend({"index": i, "prediction": models.heads[crop].labels[int(score.argmax())],
                                "scores": score.tolist()} for i, score in zip(subset, scores))
        return answers

    workload()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    durations, agreement = [], []
    for _ in range(earlier["configuration"]["repeats"]):
        torch.cuda.synchronize()
        start = time.perf_counter()
        answers = workload()
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - start)
        agreement.append(parity(answers, earlier["reference"]))
    median = statistics.median(durations)
    result = {"batch_size": args.batch_size, "seconds": durations, "median_seconds": median,
              "images_per_second": len(earlier["rows"]) / median,
              "speedup_vs_single_cpu_thread": earlier["cpu"]["1"]["median_seconds"] / median,
              "startup_seconds": startup, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "agreement_by_repetition": agreement, "input_result_sha256": file_sha256(args.results),
              "runner_sha256": file_sha256(__file__), "manifest_sha256": earlier["manifest_sha256"]}
    write(args.output, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    run(args)
