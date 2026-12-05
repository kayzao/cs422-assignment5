"""Run the local Gloo benchmark and save per-rank timings as CSV."""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

KIB = 1024
DEFAULT_SIZES_KIB = (1, 4, 16, 64, 256, 1024, 4096, 8192)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--ranks", type=int, nargs="+", default=(2, 4, 8))
    parser.add_argument("--sizes-kib", type=int, nargs="+", default=DEFAULT_SIZES_KIB)
    parser.add_argument("--fixed-kib", type=int, default=1024)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()

    if any(ranks < 1 or (ranks & (ranks - 1)) for ranks in args.ranks):
        parser.error("--ranks must be powers of two to compare all five algorithms")
    if min(args.sizes_kib) < 1 or args.fixed_kib < 1:
        parser.error("message sizes must be positive")
    if args.warmups < 0 or args.trials < 1:
        parser.error("--warmups must be nonnegative and --trials must be positive")
    if any(args.fixed_kib * KIB % ranks for ranks in args.ranks) or any(
        size * KIB % max(args.ranks) for size in args.sizes_kib
    ):
        parser.error("each message size in bytes must divide evenly across its ranks")
    return args


def _run_workers(
    ranks: int, sizes: list[int], args: argparse.Namespace, output: Path
) -> None:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")

    print(f"Benchmarking {ranks} ranks at {len(sizes)} message size(s)", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m", "torch.distributed.run",
            "--rdzv-backend=c10d",
            "--rdzv-endpoint=127.0.0.1:0",
            "--local-addr=127.0.0.1",
            "--rdzv-conf=read_timeout=10",
            f"--nproc-per-node={ranks}",
            "-m", "collective_comm.benchmark_worker",
            "--csv", str(output),
            "--warmups", str(args.warmups),
            "--trials", str(args.trials),
            "--message-bytes", *map(str, sizes),
        ],
        check=True,
        env=env,
        cwd=Path(__file__).resolve().parent,
    )


def _combine_timings(parts: list[Path], destination: Path) -> None:
    with destination.open("w", newline="", encoding="utf-8") as combined:
        for index, part in enumerate(parts):
            with part.open(newline="", encoding="utf-8") as source:
                header = source.readline()
                if index == 0:
                    combined.write(header)
                shutil.copyfileobj(source, combined)


def main() -> None:
    args = _parse_args()
    rank_counts = sorted(set(args.ranks))
    fixed_bytes = args.fixed_kib * KIB
    sweep_sizes = sorted({size * KIB for size in args.sizes_kib} | {fixed_bytes})
    metadata = {
        "backend": "gloo",
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "pytorch": version("torch"),
        "threads_per_rank": 1,
        "ranks": rank_counts,
        "size_sweep_ranks": rank_counts[-1],
        "size_sweep_bytes": sweep_sizes,
        "fixed_message_bytes": fixed_bytes,
        "warmups": args.warmups,
        "trials": args.trials,
    }

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Publish the CSV only when every rank count has completed successfully.
    with TemporaryDirectory(prefix=".benchmark-", dir=output) as directory:
        scratch = Path(directory)
        parts = []
        for ranks in rank_counts:
            sizes = sweep_sizes if ranks == rank_counts[-1] else [fixed_bytes]
            part = scratch / f"ranks-{ranks}.csv"
            _run_workers(ranks, sizes, args, part)
            parts.append(part)

        timings = scratch / "timings.csv"
        _combine_timings(parts, timings)
        settings = scratch / "run.json"
        settings.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        timings.replace(output / timings.name)
        settings.replace(output / settings.name)
    print(f"Saved timings and run settings to {output}")


if __name__ == "__main__":
    main()
