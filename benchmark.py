"""Benchmark GPU vs CPU inference for RIVA Cell Detection API."""

import argparse
import statistics
import sys
import time

import requests


def check_health(url: str, label: str) -> bool:
    try:
        r = requests.get(f"{url}/health", timeout=10)
        r.raise_for_status()
        info = r.json()
        print(f"  [{label}] status={info['status']}, device={info.get('device', '?')}, "
              f"providers={info.get('onnx_providers', '?')}")
        return True
    except Exception as e:
        print(f"  [{label}] UNAVAILABLE — {e}")
        return False


def run_benchmark(url: str, image_path: str, warmup: int, iterations: int) -> dict:
    with open(image_path, "rb") as f:
        image_data = f.read()

    # Warm-up
    for _ in range(warmup):
        requests.post(f"{url}/predict", files={"file": ("img.jpg", image_data)})

    wall_times = []
    server_times = []

    for i in range(iterations):
        start = time.perf_counter()
        r = requests.post(f"{url}/predict", files={"file": ("img.jpg", image_data)})
        wall_ms = (time.perf_counter() - start) * 1000
        r.raise_for_status()
        data = r.json()
        wall_times.append(wall_ms)
        server_times.append(data.get("inference_time_ms", 0))
        print(f"  iter {i + 1:3d}/{iterations}  wall={wall_ms:.1f}ms  "
              f"server={data.get('inference_time_ms', 0):.1f}ms  "
              f"dets={data['num_detections']}", end="\r")

    print()
    return {
        "wall": wall_times,
        "server": server_times,
    }


def print_stats(label: str, times: list[float]):
    print(f"  {label}:")
    print(f"    mean   = {statistics.mean(times):8.1f} ms")
    print(f"    median = {statistics.median(times):8.1f} ms")
    print(f"    p95    = {sorted(times)[int(len(times) * 0.95)]:8.1f} ms")
    print(f"    min    = {min(times):8.1f} ms")
    print(f"    max    = {max(times):8.1f} ms")


def main():
    parser = argparse.ArgumentParser(description="Benchmark GPU vs CPU cell detection API")
    parser.add_argument("--image", required=True, help="Path to test image")
    parser.add_argument("--gpu-url", default="http://localhost:8000", help="GPU endpoint URL")
    parser.add_argument("--cpu-url", default="http://localhost:8001", help="CPU endpoint URL")
    parser.add_argument("--warmup", type=int, default=5, help="Warm-up iterations")
    parser.add_argument("--iterations", type=int, default=20, help="Timed iterations")
    args = parser.parse_args()

    print("=== Health Check ===")
    gpu_ok = check_health(args.gpu_url, "GPU")
    cpu_ok = check_health(args.cpu_url, "CPU")

    if not gpu_ok and not cpu_ok:
        print("\nNo endpoints available. Exiting.")
        sys.exit(1)

    results = {}

    if gpu_ok:
        print(f"\n=== GPU Benchmark ({args.iterations} iterations, {args.warmup} warmup) ===")
        results["gpu"] = run_benchmark(args.gpu_url, args.image, args.warmup, args.iterations)

    if cpu_ok:
        print(f"\n=== CPU Benchmark ({args.iterations} iterations, {args.warmup} warmup) ===")
        results["cpu"] = run_benchmark(args.cpu_url, args.image, args.warmup, args.iterations)

    # Print summary
    print("\n" + "=" * 50)
    print("RESULTS SUMMARY")
    print("=" * 50)

    for target in ["gpu", "cpu"]:
        if target not in results:
            continue
        print(f"\n--- {target.upper()} ---")
        print_stats("Wall clock (request round-trip)", results[target]["wall"])
        print_stats("Server inference time", results[target]["server"])

    # Speedup
    if "gpu" in results and "cpu" in results:
        gpu_med = statistics.median(results["gpu"]["server"])
        cpu_med = statistics.median(results["cpu"]["server"])
        if gpu_med > 0:
            speedup = cpu_med / gpu_med
            print(f"\n{'=' * 50}")
            print(f"GPU speedup: {speedup:.2f}x (median server inference time)")
            print(f"  GPU median: {gpu_med:.1f} ms")
            print(f"  CPU median: {cpu_med:.1f} ms")


if __name__ == "__main__":
    main()
