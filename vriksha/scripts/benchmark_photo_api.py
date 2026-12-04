"""Measure photo-check latency and throughput across fixture uploads."""

import argparse
import getpass
import json
import mimetypes
import os
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8765")
    parser.add_argument("--pilot-auth", action="store_true")
    parser.add_argument("--requests", type=int, default=24)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--cold", action="store_true", help="Send one request without health or warmup probes")
    parser.add_argument("--expected-model")
    parser.add_argument("--expect-condition", help="Require this catalog ID for every fixture")
    parser.add_argument("--crop")
    parser.add_argument("photos", type=Path, nargs="+")
    args = parser.parse_args()
    if args.cold:
        if not args.expected_model:
            parser.error("Supply --expected-model for a probe without a health request")
        args.requests, args.concurrency, args.warmup = 1, 1, 0
    if not args.cold and (not 2 <= args.requests or not 1 <= args.concurrency <= args.requests or args.warmup < 0):
        parser.error("Use at least two requests, valid concurrency, and nonnegative warmup")
    endpoint = args.endpoint.rstrip("/")
    token = None
    if args.pilot_auth:
        if urlsplit(endpoint).scheme != "https":
            parser.error("Pilot access requires an HTTPS endpoint")
        token = os.environ.get("VRIKSHA_PILOT_ACCESS_CODE") or getpass.getpass("Pilot access code: ")
    model = args.expected_model
    if not args.cold:
        with urlopen(endpoint + "/health", timeout=110 if args.pilot_auth else 10) as response:
            reported = json.load(response)["model_version"]
        if model and model != reported:
            raise RuntimeError("The health response reports an unexpected model version")
        model = reported
    photos = [(path.read_bytes(), mimetypes.guess_type(path)[0]) for path in args.photos]
    if any(mime not in {"image/jpeg", "image/png", "image/webp"} for _, mime in photos):
        parser.error("Only JPEG, PNG and WebP fixture photos are supported")

    def check(index):
        data, mime = photos[index % len(photos)]
        request = Request(endpoint + "/v1/photo-check", data=data, headers={"Content-Type": mime})
        if args.crop:
            request.add_header("X-Crop", args.crop)
        if token:
            request.add_unredirected_header("Authorization", f"Bearer {token}")
        start = perf_counter()
        with urlopen(request, timeout=110 if args.pilot_auth else 30) as response:
            result = json.load(response)
        expected = result["condition"] is None
        if args.expect_condition:
            expected = (result["status"] == "identified" and (result["condition"] or {}).get("id") == args.expect_condition)
        if result["model_version"] != model or not expected:
            raise RuntimeError("The API returned an unexpected model version or condition")
        return (perf_counter() - start) * 1_000, result["status"]

    for index in range(args.warmup):
        check(index)
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        measurements = list(pool.map(check, range(args.requests)))
    elapsed = perf_counter() - start
    latencies, statuses = zip(*measurements)
    print(json.dumps({
        "model_version": model,
        "photos": len(photos),
        "warmup": args.warmup,
        "requests": args.requests,
        "concurrency": args.concurrency,
        "p50_ms": round(statistics.median(latencies), 1),
        "p95_ms": round(statistics.quantiles(latencies, n=20, method="inclusive")[-1], 1) if len(latencies) > 1 else None,
        "skipped_health_and_warmup": args.cold,
        "requests_per_second": round(args.requests / elapsed, 2),
        "outcomes": {status: statuses.count(status) for status in sorted(set(statuses))},
    }, indent=2))


if __name__ == "__main__":
    main()
